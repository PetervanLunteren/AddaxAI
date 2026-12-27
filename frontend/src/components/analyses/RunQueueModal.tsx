/**
 * Run Queue Modal Component
 *
 * Blocking modal that shows progress while processing queue and the
 * end-of-run "receipt" (success + a unified log table covering warnings
 * and errors) with a download option. Queue entries from this run are
 * deleted on Close.
 */

import { t } from "i18next";
import { useState, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Loader2,
  CheckCircle2,
  Download,
  Ban,
  Info,
  Tag,
  Tally5,
  LayoutDashboard,
  LifeBuoy,
} from "lucide-react";
import { basename } from "@/lib/path-utils";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { NextStepRow } from "@/components/ui/next-step-row";
import { useTaskProgress } from "@/hooks/useTaskProgress";
import { RunProgress } from "./RunProgress";
import {
  deploymentQueueApi,
  type DeploymentQueueEntry,
} from "@/api/deployment-queue";
import { toCsv } from "@/lib/csv";
import { downloadTextFile } from "@/lib/download";
import { exportDiagnosticReport } from "@/lib/diagnostic-export";

type Severity = "warning" | "error";

interface LogRow {
  severity: Severity;
  type: string;
  typeLabel: string;
  deployment: string;
  detail: string;
}

// Keep this in one place so adding a new warning/error kind is a
// one-line change. Backend emits the `type` key; frontend maps to a
// human label.
const TYPE_LABELS: Record<string, string> = {
  missing_timestamp: t("queue.issue.noTimestamp", "No capture timestamp"),
  video_processing_failure: t("queue.issue.unreadable", "Could not be read"),
  video_frames_failed: t("queue.issue.framesFailed", "Some frames not analysed"),
  skipped_by_media_filter: t("queue.issue.mediaFilter", "Skipped by 'Media to analyse'"),
  smoothing_failed: t("queue.issue.smoothingFailed", "Smoothing did not run"),
  job_failed: t("queue.issue.jobFailed", "Deployment failed"),
};

// Warnings about the run rather than about a file. Everything else in
// the warning table names a file that did not make it into the database,
// and the summary counts those as "N files skipped". A run-level warning
// counted there makes the summary claim a file was skipped when none
// was, so they are excluded from every file tally. One line to add
// another, same as TYPE_LABELS above.
// `video_frames_failed` names a file, but one that did make it in.
const RUN_LEVEL_WARNING_TYPES = new Set(["smoothing_failed", "video_frames_failed"]);

function isSkippedFileRow(row: { severity: string; type: string }): boolean {
  return row.severity === "warning" && !RUN_LEVEL_WARNING_TYPES.has(row.type);
}

// Used to split skipped-file warnings into image vs video buckets for
// the success message. Anything not matched as video is counted as
// an image (the queue only enqueues image/video media).
const IMAGE_VIDEO_RE = {
  video: /\.(mp4|mov|avi|mkv|m4v|wmv|flv|webm|mts|m2ts|3gp)$/i,
};

export function labelForType(type: string): string {
  return TYPE_LABELS[type] ?? type;
}

function deploymentNameOf(path: string): string {
  return basename(path) || path;
}

interface StoredWarning {
  type?: string;
  path?: string;
  message?: string;
}

function parseWarnings(raw: string | null): StoredWarning[] {
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) return parsed as StoredWarning[];
  } catch {
    // Legacy format: newline-joined paths, all missing_timestamp.
    return raw
      .split("\n")
      .filter(Boolean)
      .map((p) => ({ type: "missing_timestamp", path: p }));
  }
  return [];
}

function buildLogRows(entries: DeploymentQueueEntry[]): LogRow[] {
  const rows: LogRow[] = [];
  for (const entry of entries) {
    const name = deploymentNameOf(entry.folder_path);

    for (const w of parseWarnings(entry.warnings)) {
      const type = w.type || "warning";
      rows.push({
        severity: "warning",
        type,
        typeLabel: labelForType(type),
        deployment: name,
        detail: w.path || w.message || "",
      });
    }

    if (entry.status === "failed" && entry.error) {
      rows.push({
        severity: "error",
        type: "job_failed",
        typeLabel: labelForType("job_failed"),
        deployment: name,
        detail: entry.error,
      });
    }
  }
  return rows;
}

function formatLogCsv(rows: LogRow[]): string {
  return toCsv(
    ["severity", "type", "deployment", "detail"],
    rows.map((r) => [r.severity, r.type, r.deployment, r.detail]),
  );
}

function timestampSuffix(): string {
  const d = new Date();
  const pad = (n: number) => n.toString().padStart(2, "0");
  return `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
}

// PhaseRow + per-phase computation moved to ./AnalysisProgress.tsx,
// shared across every run-progress screen.

interface LogTableProps {
  rows: LogRow[];
}

function severityBadge(severity: Severity) {
  if (severity === "error") {
    return (
      <span className="inline-flex items-center rounded-md bg-destructive-subtle text-destructive-ink px-1.5 py-0.5 text-[11px] font-medium">
        {t("queue.log.errorBadge", "Error")}
      </span>
    );
  }
  return (
    <span className="inline-flex items-center rounded-md bg-warning-subtle text-warning-ink px-1.5 py-0.5 text-[11px] font-medium">
      {t("queue.log.warningBadge", "Warning")}
    </span>
  );
}

export function LogTable({ rows }: LogTableProps) {
  const warningCount = rows.filter((r) => r.severity === "warning").length;
  const errorCount = rows.filter((r) => r.severity === "error").length;

  const handleDownload = () => {
    downloadTextFile(`run-log-${timestampSuffix()}.csv`, formatLogCsv(rows));
  };

  return (
    <div className="rounded-lg border border-border bg-card">
      <div className="flex items-center justify-between gap-3 px-3 py-2 border-b border-border">
        <p className="text-sm font-medium text-foreground">
          {t("queue.log.issues", {
            count: rows.length,
            defaultValue_one: "{{count}} issue",
            defaultValue_other: "{{count}} issues",
          })}
          <span className="text-xs font-normal text-muted-foreground ml-2">
            {warningCount > 0 && (
              <span className="text-warning-ink">
                {t("queue.log.warnings", {
                  count: warningCount,
                  defaultValue_one: "{{count}} warning",
                  defaultValue_other: "{{count}} warnings",
                })}
              </span>
            )}
            {warningCount > 0 && errorCount > 0 && <span> · </span>}
            {errorCount > 0 && (
              <span className="text-destructive-ink">
                {t("queue.log.errors", {
                  count: errorCount,
                  defaultValue_one: "{{count}} error",
                  defaultValue_other: "{{count}} errors",
                })}
              </span>
            )}
          </span>
        </p>
        {/* "Logs", not "Download CSV": next to the analysis-complete
            screen a bare "CSV" reads as the run's results, but this file
            is the issue log (skipped files, errors). The download icon
            carries the verb, so the label is just the object. */}
        <Button variant="outline" onClick={handleDownload}>
          <Download className="h-4 w-4 mr-2" />
          {t("queue.log.download", "Logs")}
        </Button>
      </div>

      <div className="scroll-shade max-h-64 overflow-auto">
        <table className="w-full table-fixed text-left text-xs">
          <thead className="bg-muted text-[11px] uppercase tracking-wide text-muted-foreground sticky top-0">
            <tr>
              <th className="w-[92px] px-3 py-2 font-medium">{t("queue.log.severity", "Severity")}</th>
              <th className="w-[150px] px-3 py-2 font-medium">{t("queue.log.type", "Type")}</th>
              <th className="w-[130px] px-3 py-2 font-medium">{t("queue.log.deployment", "Deployment")}</th>
              <th className="px-3 py-2 font-medium">{t("queue.log.detail", "Detail")}</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-gray-100">
            {rows.map((r, i) => (
              <tr key={i}>
                <td className="px-3 py-2">{severityBadge(r.severity)}</td>
                <td className="truncate px-3 py-2 text-foreground" title={r.typeLabel}>
                  {r.typeLabel}
                </td>
                <td className="truncate px-3 py-2 text-muted-foreground" title={r.deployment}>
                  {r.deployment}
                </td>
                <td className="px-3 py-2 text-muted-foreground font-mono" title={r.detail}>
                  {/* A warning names a file, so it stays on one line and is
                      cut from the start: the filename survives. An error
                      is an exception message and is not cut at all, it
                      wraps. Its cause is often at the end, and a
                      screenshot of this table is often the whole bug
                      report (forum, 2026-11-11). */}
                  {r.severity === "warning" ? (
                    <span
                      className="block overflow-hidden text-ellipsis whitespace-nowrap"
                      style={{ direction: "rtl", textAlign: "left" }}
                    >
                      {r.detail}
                    </span>
                  ) : (
                    <span className="block break-words">{r.detail}</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

/** Terminal-state info passed to ``renderTerminalFooter`` so the caller
 * can render an appropriate continue / retry button row. ``close``
 * runs the modal's standard close logic (including queue-entry cleanup
 * when enabled) and resolves when done. */
export type RunQueueTerminalKind = "completed" | "failed" | "cancelled";
export interface RunQueueTerminalInfo {
  kind: RunQueueTerminalKind;
  close: () => Promise<void>;
  isClosing: boolean;
}

interface RunQueueModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  queueCount: number;
  jobIds: string[];
  projectId: string;
  queueEntryIds: string[];
  onAnalysisComplete?: () => void;
  /** Override the default terminal-state footer (New analysis +
   * Verify + Dashboard). Receives the terminal kind and a close
   * callback so the caller can chain navigation after close. When
   * omitted, the projects-mode default is rendered. */
  renderTerminalFooter?: (info: RunQueueTerminalInfo) => React.ReactNode;
  /** Folder-run "What next?" body rows on a successful completion,
   * mirroring the projects-mode rows the modal renders itself. Receives
   * the same terminal info as the footer (close + isClosing) so the
   * caller can close before navigating. Keeps the folder-run navigation
   * (updateStep + navigate) out of this shared component. Folder-run only. */
  renderTerminalNextSteps?: (info: RunQueueTerminalInfo) => React.ReactNode;
  /** Whether to delete completed/failed queue entries on close.
   * Projects mode wants this (true, default) because the queue is a
   * scratch list. Folder-run mode wants this off so the entry stays
   * available for the "you analysed this folder before" lookup. */
  deleteQueueEntriesOnClose?: boolean;
  /** Caller context. Drives wording in the terminal-state UI:
   * projects mode talks about "deployments" (the run is a batch of
   * N items from the queue), folder-run mode talks about a single
   * folder and drops the deployment count entirely. Defaults to
   * "projects" so existing callers stay unchanged. */
  mode?: "projects" | "folder-run";
}

export function RunQueueModal({
  open,
  onOpenChange,
  queueCount,
  jobIds,
  projectId,
  queueEntryIds,
  onAnalysisComplete,
  renderTerminalFooter,
  renderTerminalNextSteps,
  deleteQueueEntriesOnClose = true,
  mode = "projects",
}: RunQueueModalProps) {
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const [hasError, setHasError] = useState(false);
  const [errorMessage, setErrorMessage] = useState("");
  const [isComplete, setIsComplete] = useState(false);
  const [isClosing, setIsClosing] = useState(false);
  const [hasCancelled, setHasCancelled] = useState(false);
  const [isCancelling, setIsCancelling] = useState(false);

  useEffect(() => {
    setHasError(false);
    setErrorMessage("");
    setIsComplete(false);
    setIsClosing(false);
    setHasCancelled(false);
    setIsCancelling(false);
  }, [open]);

  const jobId = jobIds[0] || null;

  useEffect(() => {
    if (jobId) {
      setIsComplete(false);
      setHasError(false);
      setErrorMessage("");
      setHasCancelled(false);
      setIsCancelling(false);
    }
  }, [jobId]);

  const { message, phase, phaseProgress, isConnected, deploymentContext, metrics, computeDevice, cancel } = useTaskProgress({
    taskId: jobId,
    onComplete: () => {
      setIsComplete(true);
      onAnalysisComplete?.();
    },
    onError: (msg) => {
      setHasError(true);
      setErrorMessage(msg);
      // Even on failure some deployments may have completed before the
      // crash — refresh so the UI reflects whatever did land.
      onAnalysisComplete?.();
    },
    onCancelled: () => {
      setHasCancelled(true);
      setIsCancelling(false);
      // Run is done and DB state has updated; let the rest of the app
      // refresh just like on normal completion.
      onAnalysisComplete?.();
    },
  });

  // Once terminal, fetch fresh queue entries so we can inspect per-entry
  // warnings/errors without relying on stale data in the list view.
  const { data: allEntries } = useQuery({
    queryKey: ["deployment-queue", projectId],
    queryFn: () => deploymentQueueApi.list(projectId),
    enabled: open && (isComplete || hasError || hasCancelled),
  });

  const runEntries = (allEntries || []).filter((e) => queueEntryIds.includes(e.id));
  // Files with no capture date were still analysed and live in the database;
  // they are NOT skipped or failed. Keep them out of the issues table and the
  // skipped tally, and surface them as a calm note.
  const allRows = buildLogRows(runEntries);
  const datelessCount = allRows.filter((r) => r.type === "missing_timestamp").length;
  const logRows = allRows.filter((r) => r.type !== "missing_timestamp");

  // Synthesize a row for a job-level crash (no per-entry error recorded).
  if ((isComplete || hasError) && hasError && logRows.every((r) => r.severity !== "error")) {
    logRows.push({
      severity: "error",
      type: "job_failed",
      typeLabel: labelForType("job_failed"),
      deployment: "",
      detail: errorMessage || t("queue.log.unknownError", "Unknown error"),
    });
  }

  const hasJob = Boolean(jobId);
  const isWaitingForJob = !hasError && !isComplete && !hasCancelled && !hasJob;

  const handleClose = async () => {
    if (isClosing) return;
    setIsClosing(true);
    try {
      if (deleteQueueEntriesOnClose) {
        // Only delete entries that reached a terminal state in this run.
        // After a cancel, entries reset back to "pending" must survive so
        // the user can re-run them without re-adding the folders.
        const terminalStatuses = new Set(["completed", "failed"]);
        const idsToDelete = runEntries
          .filter((e) => terminalStatuses.has(e.status))
          .map((e) => e.id);
        await Promise.all(
          idsToDelete.map((id) =>
            deploymentQueueApi.remove(id).catch(() => null),
          ),
        );
      }
    } finally {
      void queryClient.invalidateQueries({
        queryKey: ["deployment-queue", projectId],
      });
      onOpenChange(false);
    }
  };

  const inTerminalState = isComplete || hasError || hasCancelled;
  const completedEntries = runEntries.filter((e) => e.status === "completed");
  const successCount = completedEntries.length;
  const completedImageTotal = completedEntries.reduce(
    (sum, e) => sum + (e.image_count || 0),
    0,
  );
  const completedVideoTotal = completedEntries.reduce(
    (sum, e) => sum + (e.video_count || 0),
    0,
  );
  const warningRows = logRows.filter(isSkippedFileRow);
  const skippedVideoCount = warningRows.filter((r) =>
    IMAGE_VIDEO_RE.video.test(r.detail),
  ).length;
  const skippedImageCount = warningRows.length - skippedVideoCount;
  const savedImageCount = Math.max(0, completedImageTotal - skippedImageCount);
  const savedVideoCount = Math.max(0, completedVideoTotal - skippedVideoCount);
  const showLogTable = inTerminalState && logRows.length > 0;

  return (
    <Dialog open={open} onOpenChange={inTerminalState ? onOpenChange : undefined}>
      <DialogContent
        className={`${showLogTable ? "sm:max-w-3xl" : "sm:max-w-xl"} [&>button.absolute]:hidden`}
      >
        <DialogHeader>
          <DialogTitle>
            {isComplete
              ? t("queue.title.complete", "Analysis complete")
              : hasCancelled
                ? t("queue.title.cancelled", "Analysis cancelled")
                : hasError
                  ? t("queue.title.failed", "Analysis failed")
                  : isCancelling
                    ? t("queue.title.cancelling", "Cancelling...")
                    : t("queue.title.running", "Analyzing")}
          </DialogTitle>
          <DialogDescription>
            {/* Wording stays true whether or not a classification model
                ran. A detection-only run gets no species at all, so any
                sentence promising one is wrong for those users. */}
            {isComplete
              ? mode === "folder-run"
                ? t("queue.about.completeFolder", "Your folder has been analysed. You can review the labels and the counts, or go straight to saving.")
                : t("queue.about.complete", "AddaxAI filled in what it found. You can accept the results as they are, but the AI makes mistakes, so a quick review is recommended.")
              : hasCancelled
                ? mode === "folder-run"
                  ? t("queue.about.cancelledFolder", "The run was stopped before finishing. Any finished detection work is kept for the next run of this folder.")
                  : t("queue.about.cancelled", "Review what finished before the run was stopped. Any finished detection work is kept for the next run of that folder.")
                : hasError
                  ? t("queue.about.failed", "The run stopped before finishing. Review the details below.")
                  : isCancelling
                    ? mode === "folder-run"
                      ? t("queue.about.stoppingFolder", "Stopping the analysis...")
                      : t("queue.about.stopping", "Stopping the current deployment...")
                    : isWaitingForJob
                      ? mode === "folder-run"
                        ? t("queue.about.preparingFolder", "Preparing the analysis...")
                        : t("queue.about.preparing", "Preparing the deployment queue...")
                      : t("queue.about.running", "AddaxAI is analysing your files...")}
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-3">
          {isComplete && !hasError && (() => {
            const failureCount = logRows.filter((r) => r.severity === "error").length;
            const warningCount = logRows.filter(isSkippedFileRow).length;
            const totalAttempted = successCount + failureCount;
            const stillLoading = runEntries.length === 0;

            const mediaParts: string[] = [];
            if (savedImageCount > 0) {
              mediaParts.push(
                t("queue.done.images", {
                  count: savedImageCount,
                  defaultValue_one: "{{count}} image",
                  defaultValue_other: "{{count}} images",
                }),
              );
            }
            if (savedVideoCount > 0) {
              mediaParts.push(
                t("queue.done.videos", {
                  count: savedVideoCount,
                  defaultValue_one: "{{count}} video",
                  defaultValue_other: "{{count}} videos",
                }),
              );
            }
            const mediaText =
              mediaParts.length === 2
                ? t("common.listAnd", "{{items}} and {{last}}", {
                    items: mediaParts[0],
                    last: mediaParts[1],
                  })
                : (mediaParts[0] ?? "");

            const hasIssues = !stillLoading && (warningCount > 0 || failureCount > 0);

            // Body string: projects mode talks about deployments, folder
            // mode drops the deployment count (always 1) and uses media
            // counts as the headline number.
            let mainText: string;
            if (mode === "folder-run") {
              if (mediaText) {
                mainText = hasIssues
                  ? t("queue.done.processed", "Processed {{items}}.", { items: mediaText })
                  : t("queue.done.success", "Successfully processed {{items}}.", { items: mediaText });
              } else {
                mainText = hasIssues
                  ? t("queue.done.processedFolder", "Processed the folder.")
                  : t("queue.done.successFolder", "Successfully processed the folder.");
              }
            } else {
              const deploymentsText =
                failureCount > 0
                  ? t("queue.done.someDeployments", {
                      done: successCount,
                      count: totalAttempted,
                      defaultValue_one: "{{done}} of {{count}} deployments",
                      defaultValue_other: "{{done}} of {{count}} deployments",
                    })
                  : t("common.deploymentCount", {
                      count: stillLoading ? queueCount : successCount,
                      defaultValue_one: "{{count}} deployment",
                      defaultValue_other: "{{count}} deployments",
                    });
              if (mediaText) {
                const values = { deployments: deploymentsText, media: mediaText };
                mainText = hasIssues
                  ? t("queue.done.processedMedia", "Processed {{deployments}} with {{media}}.", values)
                  : t("queue.done.successMedia", "Successfully processed {{deployments}} with {{media}}.", values);
              } else {
                mainText = hasIssues
                  ? t("queue.done.processed", "Processed {{items}}.", { items: deploymentsText })
                  : t("queue.done.success", "Successfully processed {{items}}.", { items: deploymentsText });
              }
            }

            // Hint at the log table so users know where the details are.
            const issueBits: string[] = [];
            if (warningCount > 0) {
              issueBits.push(t("queue.done.skipped", {
                count: warningCount,
                defaultValue_one: "{{count}} file skipped",
                defaultValue_other: "{{count}} files skipped",
              }));
            }
            if (failureCount > 0) {
              if (mode === "folder-run") {
                issueBits.push(
                  t("queue.log.errors", {
                    count: failureCount,
                    defaultValue_one: "{{count}} error",
                    defaultValue_other: "{{count}} errors",
                  }),
                );
              } else {
                issueBits.push(
                  t("queue.done.deploymentsFailed", {
                    count: failureCount,
                    defaultValue_one: "{{count}} deployment failed",
                    defaultValue_other: "{{count}} deployments failed",
                  }),
                );
              }
            }
            const issueText =
              issueBits.length > 0
                ? t("queue.done.issues", "See details below: {{issues}}.", { issues: issueBits.join(", ") })
                : "";

            const iconColor = failureCount > 0
              ? '#882000'
              : warningCount > 0
                ? 'var(--warning-ink)'
                : 'var(--primary-ink)';

            return (
              <div className="flex items-start gap-3">
                <CheckCircle2
                  className="h-5 w-5 shrink-0 mt-0.5"
                  style={{ color: iconColor }}
                />
                <div className="text-sm font-medium" style={{ color: iconColor }}>
                  {mainText} {issueText}
                </div>
              </div>
            );
          })()}

          {hasCancelled && (() => {
            const completedCount = runEntries.filter(
              (e) => e.status === "completed",
            ).length;
            const pendingCount = runEntries.filter(
              (e) => e.status === "pending",
            ).length;
            // A deployment that failed before the cancel is neither
            // completed nor back in the queue, so leaving it out made the
            // sentence not add up: "2 of 5 completed. 2 returned to the
            // queue." with a fifth unaccounted for.
            const failedCount = runEntries.filter(
              (e) => e.status === "failed",
            ).length;
            const totalInRun = runEntries.length || queueCount;

            const parts: string[] = [];
            if (mode === "folder-run") {
              parts.push(
                completedCount > 0
                  ? t("queue.cancelled.partly", "The folder was partly processed before the run was stopped.")
                  : t("queue.cancelled.before", "The run was stopped before the folder finished processing."),
              );
            } else {
              parts.push(
                t("queue.cancelled.completed", {
                  done: completedCount,
                  count: totalInRun,
                  defaultValue_one: "{{done}} of {{count}} deployment completed.",
                  defaultValue_other: "{{done}} of {{count}} deployments completed.",
                }),
              );
              if (failedCount > 0) {
                parts.push(t("queue.cancelled.failed", {
                  count: failedCount,
                  defaultValue_one: "{{count}} failed.",
                  defaultValue_other: "{{count}} failed.",
                }));
              }
              if (pendingCount > 0) {
                parts.push(
                  t("queue.cancelled.returned", {
                    count: pendingCount,
                    defaultValue_one: "{{count}} returned to the queue.",
                    defaultValue_other: "{{count}} returned to the queue.",
                  }),
                );
              }
            }
            return (
              <div className="flex items-start gap-3 rounded-md border border-warning-border bg-warning-subtle px-3 py-2 text-amber-900 dark:text-warning-ink">
                <Ban className="h-5 w-5 shrink-0 mt-0.5" />
                <div className="text-sm font-medium">
                  {parts.join(" ")}
                </div>
              </div>
            );
          })()}

          {showLogTable && <LogTable rows={logRows} />}

          {/* An error here is a pipeline failure, not something the user
              typed wrong, so the log table tells them what broke and
              nothing tells them what to do about it. This is the same
              action as Help > Export diagnostic report, offered where
              they already are.

              Errors only, never warnings: a skipped file is expected
              behaviour with its own explanation, and attaching a "report
              this" prompt to it would train people to ignore the prompt.
              Sits below the table rather than beside its "Logs" button,
              which downloads the issue list for the user's own records
              and would be easy to confuse with a bug report. */}
          {inTerminalState &&
            logRows.some((r) => r.severity === "error") && (
              <Callout
                variant="error"
                title={t("queue.failed.title", "Something went wrong during analysis")}
                action={
                  <Button
                    variant="outline"
                    size="sm"
                    className="shrink-0 gap-1.5"
                    onClick={() => void exportDiagnosticReport()}
                  >
                    <LifeBuoy className="h-4 w-4" />
                    {t("queue.exportReport", "Export diagnostic report")}
                  </Button>
                }
              >
                {t("queue.failed.help", "If the message above mentions a drive, a folder or a permission, reconnect the drive and run again. Otherwise the diagnostic report bundles the logs needed to work out why, and saves them to your Downloads folder.")}
              </Callout>
            )}

          {inTerminalState && datelessCount > 0 && (
            <div className="flex items-start gap-2 rounded-md border bg-muted/40 px-3 py-2 text-xs text-muted-foreground">
              <Info className="h-4 w-4 shrink-0 mt-0.5" />
              <span>
                {t("queue.dateless", {
                  count: datelessCount,
                  defaultValue_one: "{{count}} file had no capture date. They were still analysed and are in your data, just left out of time-based stats and charts.",
                  defaultValue_other: "{{count}} files had no capture date. They were still analysed and are in your data, just left out of time-based stats and charts.",
                })}
              </span>
            </div>
          )}

          {/* What next? comes last: the user reads what happened and any
              issues first, then decides the next step. */}
          {isComplete && mode !== "folder-run" && successCount > 0 && (
            <div className="space-y-2 pt-1">
              <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
                {t("queue.next.title", "What next?")}
              </p>
              <NextStepRow
                icon={Tag}
                title={t("queue.next.labels", "Check the labels")}
                description={t("queue.next.labelsHelp", "Check and correct the label on each detection.")}
                disabled={isClosing}
                onClick={async () => {
                  await handleClose();
                  navigate(`/projects/${projectId}/labels`);
                }}
              />
              <NextStepRow
                icon={Tally5}
                title={t("queue.next.counts", "Confirm the counts")}
                description={t("queue.next.countsHelp", "Check how many individuals the AI counted per observation.")}
                disabled={isClosing}
                onClick={async () => {
                  await handleClose();
                  navigate(`/projects/${projectId}/counts`);
                }}
              />
              <NextStepRow
                icon={LayoutDashboard}
                title={t("queue.next.dashboard", "Open the dashboard")}
                description={t("queue.next.dashboardHelp", "See an overview of what was found.")}
                disabled={isClosing}
                onClick={async () => {
                  await handleClose();
                  navigate(`/projects/${projectId}/dashboard`);
                }}
              />
            </div>
          )}

          {/* Folder-run "What next?" — the caller supplies the rows so its
              step navigation stays out of this shared component. A folder
              run has one deployment, so `isComplete` already means it
              succeeded (failure -> hasError, cancel -> hasCancelled). We do
              NOT gate on successCount here: that count comes from a queue
              query that only starts fetching once terminal, so gating on it
              would drop these rows until that async fetch lands (and hide
              them entirely if it is slow or fails). The rows only navigate,
              so they need no entry data. */}
          {isComplete &&
            mode === "folder-run" &&
            renderTerminalNextSteps && (
              <div className="space-y-2 pt-1">
                <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
                  {t("queue.next.title", "What next?")}
                </p>
                {renderTerminalNextSteps({
                  kind: "completed",
                  close: handleClose,
                  isClosing,
                })}
              </div>
            )}

          {!inTerminalState && (
            <RunProgress
              progress={{ message, phase, phaseProgress, isConnected, deploymentContext, metrics, computeDevice }}
              isWaiting={isWaitingForJob}
              isCancelling={isCancelling}
              runName="analysis"
              stoppingText={
                mode === "folder-run"
                  ? t("queue.about.stoppingFolder", "Stopping the analysis...")
                  : t("queue.about.stopping", "Stopping the current deployment...")
              }
            />
          )}
        </div>

        {inTerminalState ? (
          <DialogFooter>
            {renderTerminalFooter ? (
              renderTerminalFooter({
                kind: isComplete
                  ? "completed"
                  : hasCancelled
                    ? "cancelled"
                    : "failed",
                close: handleClose,
                isClosing,
              })
            ) : (
              <Button
                variant="outline"
                onClick={handleClose}
                disabled={isClosing}
              >
                {isClosing ? (
                  <>
                    <Loader2 className="h-4 w-4 mr-2 animate-spin" />
                    {t("queue.button.closing", "Closing...")}
                  </>
                ) : isComplete ? (
                  t("queue.button.more", "Analyse more data")
                ) : (
                  t("common.close", "Close")
                )}
              </Button>
            )}
          </DialogFooter>
        ) : hasJob && !isCancelling ? (
          <DialogFooter>
            <Button
              variant="outline"
              onClick={() => {
                setIsCancelling(true);
                cancel();
              }}
            >
              {t("common.cancel", "Cancel")}
            </Button>
          </DialogFooter>
        ) : null}
      </DialogContent>
    </Dialog>
  );
}

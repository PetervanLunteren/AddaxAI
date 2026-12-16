/**
 * The running part of the inference progress window: the note that the
 * app is on pause, the phase rows with time remaining, and the banners
 * for starting, stopping and reconnecting.
 *
 * One component for every run that blocks the app, so an analysis and a
 * distance run look and behave the same. The dialog around it, its
 * title, its Cancel button and its end summary belong to the caller
 * (`RunQueueModal`, `DistanceRunModal`).
 */

import { t } from "i18next";
import { Loader2 } from "lucide-react";
import { Callout } from "@/components/ui/callout";
import type { useTaskProgress } from "@/hooks/useTaskProgress";
import { AnalysisProgress, type PhaseRowSpec } from "./AnalysisProgress";

type TaskProgress = ReturnType<typeof useTaskProgress>;

interface RunProgressProps {
  progress: Pick<
    TaskProgress,
    | "message"
    | "phase"
    | "phaseProgress"
    | "isConnected"
    | "deploymentContext"
    | "metrics"
    | "computeDevice"
  >;
  /** No job yet: the run is still being prepared. */
  isWaiting: boolean;
  isCancelling: boolean;
  /** Which run this is, an id: it picks the text of the "stays open" note. */
  runName: "analysis" | "distances";
  /** Shown while a cancel is under way. */
  stoppingText: string;
  /** Phase rows to show instead of the analysis's own. */
  rows?: PhaseRowSpec[];
}

export function RunProgress({
  progress,
  isWaiting,
  isCancelling,
  runName,
  stoppingText,
  rows,
}: RunProgressProps) {
  const isRunning = !isWaiting && !isCancelling;
  const { message, phase, phaseProgress, isConnected, deploymentContext, metrics, computeDevice } =
    progress;

  return (
    <>
      {isRunning && (
        <Callout variant="info">
          {runName === "distances"
            ? t("analyses.run.pausedDistance", "This window stays open until the distance estimation finishes, so the rest of AddaxAI is on pause for now. It is resource intensive, so avoid other heavy tasks while it runs. Perfect moment to step outside and do some birding. Press Cancel to stop processing and return to AddaxAI.")
            : t("analyses.run.pausedAnalysis", "This window stays open until the analysis finishes, so the rest of AddaxAI is on pause for now. It is resource intensive, so avoid other heavy tasks while it runs. Perfect moment to step outside and do some birding. Press Cancel to stop processing and return to AddaxAI.")}
        </Callout>
      )}

      {isWaiting && (
        <div className="flex items-center gap-3">
          <Loader2 className="h-5 w-5 animate-spin text-primary-ink" />
          <span className="text-sm font-medium">{message || t("analyses.run.initializing", "Initializing...")}</span>
        </div>
      )}

      {isCancelling && (
        <div className="flex items-center gap-3 rounded-md border border-warning-border bg-warning-subtle px-3 py-2 text-amber-900 dark:text-warning-ink">
          <Loader2 className="h-4 w-4 animate-spin shrink-0" />
          <span className="text-sm font-medium">{stoppingText}</span>
        </div>
      )}

      {!isWaiting && (
        <AnalysisProgress
          phase={phase}
          phaseProgress={phaseProgress}
          metrics={metrics}
          computeDevice={computeDevice}
          deploymentContext={deploymentContext}
          message={message}
          rows={rows}
        />
      )}

      {isRunning && !isConnected && (
        <div className="bg-warning-subtle border border-warning-border rounded-lg p-3">
          <p className="text-xs text-warning-ink">
            <strong>{t("analyses.run.connecting", "Connecting to progress updates...")}</strong>
          </p>
        </div>
      )}
    </>
  );
}

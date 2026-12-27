/**
 * The progress window of a comparison: the same window as an analysis,
 * with one row per model. A finished run closes it, because the page then
 * shows the result; a failed or cancelled one says so first.
 */

import { t } from "i18next";
import { useState } from "react";

import type { ComparisonRun } from "../../api/comparisons";
import { useTaskProgress } from "../../hooks/useTaskProgress";
import { comparisonRows } from "../../lib/model-compare";
import { RunProgress } from "../analyses/RunProgress";
import { Button } from "../ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "../ui/dialog";

export function ComparisonRunModal({
  run,
  modelNames,
  onCompleted,
  onClose,
}: {
  run: ComparisonRun;
  modelNames: { a: string; b: string };
  onCompleted: () => void;
  /** After a failed or cancelled run, which leaves no result. */
  onClose: () => void;
}) {
  const [isCancelling, setIsCancelling] = useState(false);
  const [ended, setEnded] = useState<{ error: string | null } | null>(null);
  const progress = useTaskProgress({
    taskId: run.id,
    onComplete: onCompleted,
    onError: (error) =>
      setEnded({ error: error || t("queue.log.unknownError", "Unknown error") }),
    onCancelled: () => setEnded({ error: null }),
  });

  const title = ended
    ? ended.error
      ? t("compare.run.failed", "Comparison failed")
      : t("compare.run.cancelled", "Comparison cancelled")
    : isCancelling
      ? t("compare.run.cancelling", "Cancelling...")
      : t("compare.run.title", "Comparing models");

  return (
    <Dialog open onOpenChange={ended ? (open) => !open && onClose() : undefined}>
      <DialogContent className="sm:max-w-xl [&>button.absolute]:hidden">
        <DialogHeader>
          <DialogTitle>{title}</DialogTitle>
          <DialogDescription>
            {ended
              ? (ended.error ?? t("compare.run.cancelledHelp", "Nothing of this comparison is kept."))
              : t("compare.run.models", "Model A: {{a}}. Model B: {{b}}.", modelNames)}
          </DialogDescription>
        </DialogHeader>
        {!ended && (
          <div className="space-y-3">
            <RunProgress
              progress={progress}
              isWaiting={false}
              isCancelling={isCancelling}
              runName="analysis"
              stoppingText={t("compare.run.stopping", "Stopping the comparison...")}
              rows={comparisonRows(
                progress.deploymentContext ?? { videoCount: 0, imageCount: 0 },
                run.request.model_a.model_id === run.request.model_b.model_id,
              )}
            />
          </div>
        )}
        {ended ? (
          <DialogFooter>
            <Button variant="outline" onClick={onClose}>
              {t("common.close", "Close")}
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
              {t("common.cancel", "Cancel")}
            </Button>
          </DialogFooter>
        ) : null}
      </DialogContent>
    </Dialog>
  );
}

/**
 * The one window that sets up models that are not ready: it lists them
 * with what each needs, and after "Set up" prepares them one by one.
 * Nothing downloads unasked. Opens when `models` is set.
 *
 * Used for a project's own models (`ModelSetupRequiredDialog`) and for the
 * depth model of distance estimation, so the question and what follows are
 * the same everywhere. One model at a time: two builds of the same
 * environment at once would collide.
 *
 * The run is built from the same parts as every other model download
 * (`useModelPrepare`, `useTaskProgress`, `ModelPreparationView`,
 * `ModelPreparationErrorView`): progress, cancel, retry and the licence
 * step look and behave the same wherever a download starts.
 */

import { t } from "i18next";
import { useQueryClient } from "@tanstack/react-query";
import { AlertTriangle } from "lucide-react";
import { useEffect, useState } from "react";

import { invalidateModelMetadata } from "../../api/models";
import type { SetupModel } from "../../api/types";
import { useModelPrepare } from "../../hooks/useModelPrepare";
import { useTaskProgress } from "../../hooks/useTaskProgress";
import { ModelPreparationErrorView } from "../projects/ModelPreparationErrorView";
import { ModelPreparationView } from "../projects/ModelPreparationView";
import { Button } from "../ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "../ui/dialog";

interface ModelSetupDialogProps {
  /** The models to set up, in the order to do it; null keeps the dialog
   *  closed. */
  models: SetupModel[] | null;
  /** Called once, with true when every model is ready to use. */
  onClose: (ready: boolean) => void;
}

function describeNeeds(model: SetupModel): string {
  if (model.needs_weights && model.needs_env) return t("models.setup.needsBoth", "Needs weights and environment");
  if (model.needs_weights) return t("models.setup.needsWeights", "Needs weights");
  if (model.needs_env) return t("models.setup.needsEnvironment", "Needs environment");
  return t("models.setup.needsSetup", "Needs setup");
}

export function ModelSetupDialog({ models, onClose }: ModelSetupDialogProps) {
  const queryClient = useQueryClient();
  // The run: the models still to do, the first one being prepared, and how
  // many there were. Null while the dialog asks. A copy taken at "Set up",
  // because a caller's list shrinks as models become ready.
  const [run, setRun] = useState<{ left: SetupModel[]; total: number } | null>(null);
  const [taskId, setTaskId] = useState<string | null>(null);
  const [error, setError] = useState<{ message: string; kind?: string } | null>(null);
  const current = run?.left[0] ?? null;

  const { prepare, agplDialog } = useModelPrepare({
    onStarted: (_id, newTaskId) => setTaskId(newTaskId),
    onError: (_id, message) => setError({ message }),
    onDeclined: () => onClose(false),
  });

  const progress = useTaskProgress({
    taskId,
    // Read when the task starts, so `run` here is the run of this task.
    onComplete: () => {
      setTaskId(null);
      if (!run) return;
      invalidateModelMetadata(queryClient, run.left[0].model_id);
      const left = run.left.slice(1);
      if (left.length === 0) {
        onClose(true);
        return;
      }
      setRun({ left, total: run.total });
      void prepare(left[0].model_id);
    },
    onError: (message, kind) => {
      setTaskId(null);
      setError({ message, kind });
    },
    onCancelled: () => {
      setTaskId(null);
      onClose(false);
    },
  });

  // Every opening asks again.
  useEffect(() => {
    if (models === null) {
      setRun(null);
      setTaskId(null);
      setError(null);
    }
  }, [models]);

  const start = () => {
    if (!models?.length) return;
    setRun({ left: models, total: models.length });
    void prepare(models[0].model_id);
  };

  const cancel = () => {
    // Over the WebSocket; the worker stops and replies "cancelled".
    if (taskId) progress.cancel();
    else onClose(false);
  };

  const several = (models?.length ?? 0) > 1;
  const currentName =
    run && current && run.total > 1
      ? t("models.setup.position", "{{model}} ({{number}} of {{total}})", {
          model: current.friendly_name,
          number: run.total - run.left.length + 1,
          total: run.total,
        })
      : (current?.friendly_name ?? "");

  return (
    <>
      <Dialog open={models !== null} onOpenChange={(open) => !open && cancel()}>
        <DialogContent className="max-w-xl" nonDismissable={run !== null}>
          {error && current ? (
            <ModelPreparationErrorView
              errorMessage={error.message}
              errorKind={error.kind}
              onRetry={() => {
                setError(null);
                void prepare(current.model_id);
              }}
              onCancel={() => onClose(false)}
            />
          ) : current ? (
            <ModelPreparationView
              modelName={currentName}
              modelEmoji={current.emoji}
              progress={progress.progress}
              message={progress.message}
              onCancel={cancel}
            />
          ) : (
            <>
              <DialogHeader>
                <DialogTitle className="flex items-center gap-2">
                  <AlertTriangle className="h-5 w-5 shrink-0 text-bad-ink" />
                  {several ? t("models.setup.titleSome", "Some models need setup") : t("models.setup.titleOne", "This model needs setup")}
                </DialogTitle>
                <DialogDescription>
                  {several
                    ? t("models.setup.helpSome", "Before you can go on, the following models need to be downloaded or rebuilt.")
                    : t("models.setup.helpOne", "Before you can go on, the following model needs to be downloaded or rebuilt.")}
                </DialogDescription>
              </DialogHeader>
              <div className="space-y-3 py-2">
                {models?.map((model) => (
                  <div key={model.model_id} className="rounded-md border p-3">
                    <div className="truncate text-sm font-medium">
                      <span aria-hidden="true">{model.emoji}</span> {model.friendly_name}
                    </div>
                    <div className="text-xs text-muted-foreground">{describeNeeds(model)}</div>
                  </div>
                ))}
              </div>
              <DialogFooter>
                <Button variant="outline" onClick={() => onClose(false)}>
                  {t("common.cancel", "Cancel")}
                </Button>
                <Button onClick={start}>{t("models.setup.start", "Set up")}</Button>
              </DialogFooter>
            </>
          )}
        </DialogContent>
      </Dialog>
      {agplDialog}
    </>
  );
}

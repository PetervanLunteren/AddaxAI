/**
 * Setup of one model by id, outside a project's model selection: the
 * download and the environment build, with progress, cancel, retry and the
 * licence step. Opens when `request` is set, says what the setup will do
 * and starts when the user clicks "Set up": nothing downloads unasked.
 *
 * Built from the same parts as the folder-run model step
 * (`useModelPrepare`, `useTaskProgress`, `ModelPreparationView`,
 * `ModelPreparationErrorView`), so a download looks and behaves the same
 * wherever it starts.
 */

import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";

import { invalidateModelMetadata } from "../../api/models";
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
import { ModelNeeds, type ModelNeedsInfo } from "./ModelNeeds";

interface ModelSetupDialogProps {
  /** The model to set up and what it needs; null keeps the dialog closed. */
  request: ({ modelId: string } & ModelNeedsInfo) | null;
  modelName: string;
  modelEmoji: string;
  /** Called once, with true when the model is ready to use. */
  onClose: (ready: boolean) => void;
}

export function ModelSetupDialog({
  request,
  modelName,
  modelEmoji,
  onClose,
}: ModelSetupDialogProps) {
  const queryClient = useQueryClient();
  const modelId = request?.modelId ?? null;
  // False while the dialog asks, true once the user clicked "Set up".
  const [started, setStarted] = useState(false);
  const [taskId, setTaskId] = useState<string | null>(null);
  const [error, setError] = useState<{ message: string; kind?: string } | null>(null);

  const progress = useTaskProgress({
    taskId,
    onComplete: () => {
      invalidateModelMetadata(queryClient, modelId);
      setTaskId(null);
      onClose(true);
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

  const { prepare, agplDialog } = useModelPrepare({
    onStarted: (_id, newTaskId) => setTaskId(newTaskId),
    onError: (_id, message) => setError({ message }),
    onDeclined: () => onClose(false),
  });

  // Every opening asks again.
  useEffect(() => {
    if (modelId === null) setStarted(false);
  }, [modelId]);

  const start = () => {
    if (modelId === null) return;
    setStarted(true);
    setError(null);
    void prepare(modelId);
  };

  const cancel = () => {
    // Over the WebSocket; the worker stops and replies "cancelled".
    if (taskId) progress.cancel();
    else onClose(false);
  };

  return (
    <>
      <Dialog open={modelId !== null} onOpenChange={(open) => !open && cancel()}>
        <DialogContent className="max-w-xl" nonDismissable>
          {!started && request ? (
            <>
              <DialogHeader>
                <DialogTitle>This model needs setup</DialogTitle>
                <DialogDescription>
                  Before you can go on, the following model needs to be downloaded or rebuilt.
                </DialogDescription>
              </DialogHeader>
              <div className="rounded-md border p-3">
                <ModelNeeds name={modelName} emoji={modelEmoji} needs={request} />
              </div>
              <DialogFooter>
                <Button variant="outline" onClick={() => onClose(false)}>
                  Cancel
                </Button>
                <Button onClick={start}>Set up</Button>
              </DialogFooter>
            </>
          ) : error ? (
            <ModelPreparationErrorView
              errorMessage={error.message}
              errorKind={error.kind}
              onRetry={start}
              onCancel={() => onClose(false)}
            />
          ) : (
            <ModelPreparationView
              modelName={modelName}
              modelEmoji={modelEmoji}
              progress={progress.progress}
              message={progress.message}
              onCancel={cancel}
            />
          )}
        </DialogContent>
      </Dialog>
      {agplDialog}
    </>
  );
}

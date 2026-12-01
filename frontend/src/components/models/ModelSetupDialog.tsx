/**
 * Setup of one model by id, outside a project's model selection: the
 * download and the environment build, with progress, cancel, retry and the
 * licence step. Opens when `modelId` is set and starts at once.
 *
 * Built from the same parts as the folder-run model step
 * (`useModelPrepare`, `useTaskProgress`, `ModelPreparationView`,
 * `ModelPreparationErrorView`), so a download looks and behaves the same
 * wherever it starts.
 */

import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";

import { invalidateModelMetadata } from "../../api/models";
import { useModelPrepare } from "../../hooks/useModelPrepare";
import { useTaskProgress } from "../../hooks/useTaskProgress";
import { ModelPreparationErrorView } from "../projects/ModelPreparationErrorView";
import { ModelPreparationView } from "../projects/ModelPreparationView";
import { Dialog, DialogContent } from "../ui/dialog";

interface ModelSetupDialogProps {
  /** The model to set up; null keeps the dialog closed. */
  modelId: string | null;
  modelName: string;
  modelEmoji: string;
  /** Called once, with true when the model is ready to use. */
  onClose: (ready: boolean) => void;
}

export function ModelSetupDialog({
  modelId,
  modelName,
  modelEmoji,
  onClose,
}: ModelSetupDialogProps) {
  const queryClient = useQueryClient();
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

  // Start once per opening.
  const startedFor = useRef<string | null>(null);
  useEffect(() => {
    if (modelId === null) {
      startedFor.current = null;
      return;
    }
    if (startedFor.current === modelId) return;
    startedFor.current = modelId;
    setError(null);
    void prepare(modelId);
  }, [modelId, prepare]);

  const cancel = () => {
    // Over the WebSocket; the worker stops and replies "cancelled".
    if (taskId) progress.cancel();
    else onClose(false);
  };

  return (
    <>
      <Dialog open={modelId !== null} onOpenChange={(open) => !open && cancel()}>
        <DialogContent className="max-w-xl" nonDismissable>
          {error ? (
            <ModelPreparationErrorView
              errorMessage={error.message}
              errorKind={error.kind}
              onRetry={() => {
                setError(null);
                if (modelId) void prepare(modelId);
              }}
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

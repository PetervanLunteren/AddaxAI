/**
 * Asks to set up the models of the current project that are not ready for
 * inference. It only decides when to ask; the window and the setup itself
 * are `ModelSetupDialog`, shared with the depth model.
 *
 * Two entry points:
 *  - Opens by itself when /model-readiness reports `ready: false`.
 *  - Forced open again by the QueueCard check before an analysis.
 *
 * The backend lists the missing models in pipeline order (det → cls → emb),
 * which is the order they are set up in.
 */

import { useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { projectsApi } from "@/api/projects";
import { useModelSetupGate } from "@/lib/model-setup-gate";
import { ModelSetupDialog } from "./ModelSetupDialog";

interface ModelSetupRequiredDialogProps {
  projectId: string;
}

export function ModelSetupRequiredDialog({ projectId }: ModelSetupRequiredDialogProps) {
  const queryClient = useQueryClient();
  const [dismissed, setDismissed] = useState(false);
  const { forceOpen, reset: resetForceOpen } = useModelSetupGate();

  // Asked when the project opens, when this dialog closes, and when the
  // window gets focus after the answer went stale. The Run button asks
  // again itself (`QueueCard`). Not on a timer: each answer starts every
  // model's Python once, about a second of work on Windows.
  const { data } = useQuery({
    queryKey: ["project-model-readiness", projectId],
    queryFn: () => projectsApi.getModelReadiness(projectId),
    enabled: !!projectId,
  });

  // Ask again for another project, and once everything is ready.
  const ready = data?.ready;
  useEffect(() => {
    setDismissed(false);
    resetForceOpen();
  }, [projectId, ready, resetForceOpen]);

  const open = !!data && data.missing.length > 0 && (!dismissed || forceOpen);

  return (
    <ModelSetupDialog
      models={open ? data.missing : null}
      onClose={() => {
        // Closed until the next request: after a setup the readiness is
        // read again, after a cancel the user said not now.
        setDismissed(true);
        resetForceOpen();
        void queryClient.invalidateQueries({
          queryKey: ["project-model-readiness", projectId],
        });
      }}
    />
  );
}

/**
 * Model Preparation Error View Component
 *
 * Shows when model preparation fails.
 * Offers retry and cancel options.
 */

import { t } from "i18next";
import { AlertTriangle, RotateCw, ArrowLeft } from "lucide-react";
import { Button } from "../ui/button";
import { DialogDescription, DialogHeader, DialogTitle } from "../ui/dialog";
import { ContinueWithoutRevocationChecks } from "../setup/ContinueWithoutRevocationChecks";

interface ModelPreparationErrorViewProps {
  errorMessage: string;
  onRetry: () => void;
  onCancel: () => void;
  /** From the failed task. Only "tls_revocation" today, which unlocks
   * the extra choice below the common-causes list. */
  errorKind?: string;
}

export function ModelPreparationErrorView({
  errorMessage,
  onRetry,
  onCancel,
  errorKind,
}: ModelPreparationErrorViewProps) {
  const isRevocationFailure = errorKind === "tls_revocation";

  return (
    <>
      <DialogHeader>
        <DialogTitle>{t("projectForm.prepare.failed", "Preparation failed")}</DialogTitle>
        <DialogDescription>{t("projectForm.prepare.failedHelp", "An error occurred while preparing the model")}</DialogDescription>
      </DialogHeader>

      <div className="py-6 space-y-6">
        {/* Error Icon */}
        <div className="flex flex-col items-center gap-4 text-center">
          <div className="rounded-full bg-destructive-subtle p-4">
            <AlertTriangle className="h-8 w-8 text-destructive-ink" />
          </div>

          {/* Error Message */}
          <div className="space-y-2">
            <h3 className="font-semibold text-red-900 dark:text-destructive-ink">{t("projectForm.prepare.failed", "Preparation failed")}</h3>
            <p className="text-sm text-muted-foreground max-w-md">{errorMessage}</p>
          </div>
        </div>

        {/* Troubleshooting Tips. Suppressed for a cause we can name: a
            guess list under a precise diagnosis only muddies it. */}
        {!isRevocationFailure && (
          <div className="bg-muted/50 rounded-md p-4 text-sm space-y-2">
            <p className="font-medium">{t("projectForm.prepare.causes", "Common causes:")}</p>
            <ul className="list-disc list-inside space-y-1 text-muted-foreground">
              <li>{t("projectForm.prepare.causeNetwork", "Network connection interrupted")}</li>
              <li>{t("projectForm.prepare.causeDisk", "Insufficient disk space")}</li>
              <li>{t("projectForm.prepare.causeServer", "Download server temporarily unavailable")}</li>
            </ul>
          </div>
        )}

        {isRevocationFailure && (
          <ContinueWithoutRevocationChecks onRetry={onRetry} />
        )}
      </div>

      {/* Action Buttons */}
      <div className="flex flex-wrap justify-between gap-3">
        <Button type="button" variant="outline" onClick={onCancel} className="gap-2">
          <ArrowLeft className="h-4 w-4" />
          {t("projectForm.prepare.back", "Back to form")}
        </Button>
        <Button type="button" onClick={onRetry} className="gap-2">
          <RotateCw className="h-4 w-4" />
          {t("projectForm.prepare.retry", "Retry preparation")}
        </Button>
      </div>
    </>
  );
}

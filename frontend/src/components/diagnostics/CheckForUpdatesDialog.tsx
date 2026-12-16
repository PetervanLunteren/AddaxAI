/**
 * Check for updates dialog.
 *
 * Shows how the installed build compares to the newest published
 * release. Opened from the Help menu, or from the startup toast that
 * appears when an update is waiting (see MenuCommands).
 *
 * The comparison itself lives in useLatestRelease, shared with that
 * toast so the two can never tell the user different things. Both read
 * one query, so a launch costs one request whether or not the dialog is
 * opened; there is still no background polling, which keeps us clear of
 * GitHub's unauthenticated rate limit (60 req/hour/IP).
 */

import { t } from "i18next";
import { ArrowUpRight } from "lucide-react";
import { Button } from "../ui/button";
import { Callout } from "../ui/callout";
import { formatVersion } from "@/lib/version";
import {
  ALL_RELEASE_NOTES_URL,
  useLatestRelease,
} from "@/hooks/useLatestRelease";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "../ui/dialog";

/**
 * Release notes arrive as short "- item" bullet lines. Strip the bullet
 * markers and render as a list; a release without notes yields an empty
 * array and the section is omitted.
 */
function noteLines(body: string | null): string[] {
  if (!body) return [];
  return body
    .split("\n")
    .map((line) => line.trim().replace(/^[-*]\s+/, ""))
    .filter((line) => line.length > 0);
}

interface CheckForUpdatesDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  currentVersion: string;
}

export function CheckForUpdatesDialog({
  open,
  onOpenChange,
  currentVersion,
}: CheckForUpdatesDialogProps) {
  const {
    latest,
    latestNotes,
    current,
    downloadUrl,
    upToDate,
    ahead,
    isLoading,
    error,
  } = useLatestRelease(currentVersion, open);

  const notes = noteLines(latestNotes);

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-lg">
        <DialogHeader>
          <DialogTitle>{t("updates.check.title", "Check for updates")}</DialogTitle>
          <DialogDescription>
            {t("updates.check.help", "Compares your installed version to the latest available release.")}
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-3 text-sm">
          <Row label={t("updates.check.installed", "Installed")} value={formatVersion(current)} />

          {isLoading && (
            <Row label={t("updates.check.latest", "Latest")} value={t("updates.check.checking", "checking...")} muted />
          )}

          {error && (
            <Callout variant="error" size="compact">
              {t("updates.check.failed", "Could not check for updates: {{reason}}. Check your internet connection.", {
                reason: error.message,
              })}
            </Callout>
          )}

          {latest && (
            <>
              <Row label={t("updates.check.latest", "Latest")} value={formatVersion(latest)} />
              {upToDate ? (
                <Callout variant="success" size="compact">
                  {t("updates.check.upToDate", "You're on the latest version.")}
                </Callout>
              ) : ahead ? (
                <Callout variant="info" size="compact">
                  {t("updates.check.ahead", "You're running a build that is newer than the latest release.")}
                </Callout>
              ) : (
                <Callout variant="info">
                  <div className="space-y-2">
                    <div>{t("updates.check.newer", "A newer version is available.")}</div>
                    {notes.length > 0 && (
                      <ul className="scroll-shade max-h-72 list-disc space-y-1 overflow-y-auto pl-4">
                        {notes.map((line, i) => (
                          <li key={i}>{line}</li>
                        ))}
                      </ul>
                    )}
                    <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                      <a
                        href={downloadUrl}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 text-blue-900 dark:text-info-ink underline hover:no-underline"
                      >
                        {t("updates.check.download", "Download the latest version")}
                        <ArrowUpRight className="h-3.5 w-3.5" />
                      </a>
                      <a
                        href={ALL_RELEASE_NOTES_URL}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 text-blue-900 dark:text-info-ink underline hover:no-underline"
                      >
                        {t("updates.check.allNotes", "All release notes")}
                        <ArrowUpRight className="h-3.5 w-3.5" />
                      </a>
                    </div>
                  </div>
                </Callout>
              )}
            </>
          )}
        </div>

        <DialogFooter>
          <Button onClick={() => onOpenChange(false)}>{t("common.close", "Close")}</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

interface RowProps {
  label: string;
  value: string;
  muted?: boolean;
}

function Row({ label, value, muted }: RowProps) {
  return (
    <div className="flex items-center justify-between">
      <span className="text-muted-foreground">{label}</span>
      <span className={muted ? "text-muted-foreground" : "font-mono"}>
        {value}
      </span>
    </div>
  );
}

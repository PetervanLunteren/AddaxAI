/**
 * Restore database from backup.
 *
 * Lists the app's own backups (daily / before-update / before-restore /
 * manual) as dated cards, newest first, so the user picks a restore point
 * instead of hunting the filesystem. An escape hatch ("Restore from a
 * file…") still opens Electron's picker for backups saved to a custom
 * folder. The chosen source is validated by the backend, which writes the
 * .restore-on-next-launch marker; we then ask Electron to relaunch and the
 * next process swaps the file in (snapshotting the current DB first).
 *
 * Type-to-confirm `RESTORE`, gated on a backup being selected first.
 */

import { t } from "i18next";
import { useEffect, useMemo, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Check, FileSearch } from "lucide-react";
import { backupApi, type BackupEntry, type BackupKind } from "../../api/backup";
import { formatAuditWhen } from "../../lib/auditTime";
import { formatDecimals } from "../../lib/numbers";
import { basename } from "../../lib/path-utils";
import { cn } from "../../lib/utils";
import { Callout } from "../ui/callout";
import { TypeToConfirmDialog } from "../ui/type-to-confirm-dialog";

interface RestoreBackupDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

const FILE_FILTERS = [{ name: t("backup.restore.fileType", "SQLite database"), extensions: ["db"] }];

interface Flavour {
  /** Badge text: the coarse human-vs-machine distinction. */
  label: string;
  /** Sub-line: the specific reason this snapshot exists. */
  sub: string;
  /** Badge colour classes. */
  badge: string;
}

const BADGE_AUTO = cn("text-primary-ink bg-primary/10 border-primary/30");
const BADGE_MANUAL = cn("text-muted-foreground bg-transparent border-border");

// The badge stays coarse (Automatic vs Manual); the sub-line carries the
// specific flavour so the user can read the detail without a rainbow of
// badges.
const FLAVOUR: Record<BackupKind, Flavour> = {
  daily: { label: t("backup.kind.automatic", "Automatic"), sub: t("backup.kind.daily", "automatic daily backup"), badge: BADGE_AUTO },
  "pre-upgrade": {
    label: t("backup.kind.automatic", "Automatic"),
    sub: t("backup.kind.preUpgrade", "saved before an app update"),
    badge: BADGE_AUTO,
  },
  "pre-restore": {
    label: t("backup.kind.automatic", "Automatic"),
    sub: t("backup.kind.preRestore", "saved before a restore"),
    badge: BADGE_AUTO,
  },
  manual: { label: t("backup.kind.manual", "Manual"), sub: t("backup.kind.manualHelp", "you saved this"), badge: BADGE_MANUAL },
};

function formatBytes(n: number): string {
  if (n < 1024) return `${Math.round(n)} B`;
  const kb = n / 1024;
  if (kb < 999.5) return `${Math.round(kb)} KB`;
  const mb = kb / 1024;
  if (mb < 999.95) return `${formatDecimals(mb, 1)} MB`;
  return `${formatDecimals(mb / 1024, 1)} GB`;
}

export function RestoreBackupDialog({
  open,
  onOpenChange,
}: RestoreBackupDialogProps) {
  // A card selection (a backups-folder path) or a custom file the user
  // browsed to. Exactly one is active; the custom pick clears the card.
  const [selectedPath, setSelectedPath] = useState<string | null>(null);
  const [customPath, setCustomPath] = useState<string | null>(null);
  const [pickError, setPickError] = useState<string | null>(null);

  const { data, isLoading } = useQuery({
    queryKey: ["backups"],
    queryFn: backupApi.list,
    enabled: open,
  });
  const entries = useMemo((): BackupEntry[] => data?.entries ?? [], [data]);

  useEffect(() => {
    if (!open) {
      setSelectedPath(null);
      setCustomPath(null);
      setPickError(null);
    }
  }, [open]);

  // Pre-select the newest backup once the list loads (nothing chosen yet).
  useEffect(() => {
    if (open && selectedPath === null && customPath === null && entries.length) {
      setSelectedPath(entries[0].path);
    }
  }, [open, entries, selectedPath, customPath]);

  const sourcePath = customPath ?? selectedPath;

  const pick = async () => {
    setPickError(null);
    if (!window.electronAPI?.openFile) {
      setPickError(t("backup.restore.desktopOnly", "File picker is only available in the desktop app."));
      return;
    }
    const path = await window.electronAPI.openFile({
      title: t("backup.restore.select", "Select database backup"),
      filters: FILE_FILTERS,
    });
    if (path) {
      setCustomPath(path);
      setSelectedPath(null);
    }
  };

  const restore = useMutation({
    mutationFn: () => {
      if (!sourcePath) throw new Error("No backup selected.");
      return backupApi.restore(sourcePath);
    },
    onSuccess: async () => {
      // Marker written; relaunch so the next process swaps the DB in
      // before init_db. In the browser (dev) we just close.
      if (window.electronAPI?.relaunchApp) {
        await window.electronAPI.relaunchApp();
      } else {
        onOpenChange(false);
      }
    },
  });

  // A refusal belongs to the backup it was raised for. Without this it
  // stays on screen under the next pick, which may be a fine one.
  const { reset: clearRestoreError } = restore;
  useEffect(() => {
    clearRestoreError();
  }, [sourcePath, clearRestoreError]);

  return (
    <TypeToConfirmDialog
      open={open}
      onOpenChange={onOpenChange}
      title={t("backup.restore.title", "Restore database from backup")}
      description={t("backup.restore.help", "Pick a point to roll back to. AddaxAI restarts to finish the swap. A snapshot of the current database is saved first, so this is reversible.")}
      confirmWord="RESTORE"
      confirmLabel={t("backup.restore.submit", "Restore and restart")}
      pendingLabel={t("backup.restore.busy", "Restoring…")}
      onConfirm={() => restore.mutate()}
      isPending={restore.isPending}
      error={
        restore.isError
          ? ((restore.error as Error)?.message ??
            t("backup.restore.failed", "Restore failed. The backup file may be corrupt."))
          : null
      }
      disabled={sourcePath === null}
      variant="destructive"
    >
      {/* The last sentence is for the user whose analysis was cut short
          by a crash or a power cut. That work was never in any backup, so
          a restore cannot bring it back, and without this line they loop
          through restores looking for it. */}
      <Callout variant="info">
        {t("backup.restore.untouched", "Your images and videos are never touched. Only the database is swapped. An analysis that was interrupted is not in any backup; run that analysis again instead.")}
      </Callout>

      <div className="space-y-2">
        <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
          {t("backup.restore.list", "Backups in AddaxAI")}
        </p>
        <div className="scroll-shade max-h-64 space-y-1.5 overflow-y-auto rounded-lg border bg-muted/30 p-2">
          {isLoading ? (
            <p className="py-6 text-center text-sm text-muted-foreground">
              {t("backup.restore.loading", "Loading backups…")}
            </p>
          ) : entries.length === 0 ? (
            <p className="py-6 text-center text-sm text-muted-foreground">
              {t("backup.restore.empty", "No automatic or manual backups yet. You can still restore from a file below.")}
            </p>
          ) : (
            entries.map((e) => {
              const f = FLAVOUR[e.kind];
              const when = formatAuditWhen(e.created_utc);
              // A manual backup's note says why it exists, which beats
              // the generic "you saved this".
              const sub = e.note ? e.note.replace(/-/g, " ") : f.sub;
              const isSel = !customPath && selectedPath === e.path;
              return (
                <button
                  key={e.path}
                  type="button"
                  onClick={() => {
                    setSelectedPath(e.path);
                    setCustomPath(null);
                  }}
                  className={cn(
                    "flex w-full items-center gap-3 rounded-lg border p-2.5 text-left transition-colors",
                    isSel
                      ? "border-primary-ink bg-primary/10"
                      : "hover:border-border hover:bg-muted/50",
                  )}
                >
                  <span
                    className={cn(
                      "grid h-4 w-4 shrink-0 place-items-center rounded-full border-2",
                      isSel ? "border-primary-ink" : "border-muted-foreground/40",
                    )}
                  >
                    {isSel && (
                      <span className="h-2 w-2 rounded-full bg-primary-ink" />
                    )}
                  </span>
                  <span className="min-w-0 flex-1">
                    <span className="block text-sm font-semibold">
                      {when.rel}
                    </span>
                    <span className="block truncate text-xs text-muted-foreground tabular-nums">
                      {when.abs} · {sub}
                    </span>
                  </span>
                  <span className="flex shrink-0 flex-col items-end gap-1">
                    <span
                      className={cn(
                        "rounded-full border px-2 py-0.5 text-[10px] font-bold uppercase tracking-wide",
                        f.badge,
                      )}
                    >
                      {f.label}
                    </span>
                    <span className="text-[11px] text-muted-foreground tabular-nums">
                      {formatBytes(e.size_bytes)}
                    </span>
                  </span>
                </button>
              );
            })
          )}
        </div>

        {/* Escape hatch: a backup the user saved to their own folder. */}
        <button
          type="button"
          onClick={pick}
          disabled={restore.isPending}
          className="mt-1 flex w-full items-center gap-3 rounded-lg border border-dashed p-2.5 text-left transition-colors hover:border-primary/40 hover:bg-primary/5 disabled:opacity-50"
        >
          <span className="grid h-7 w-7 shrink-0 place-items-center rounded-md bg-primary/10 text-primary-ink">
            <FileSearch className="h-4 w-4" />
          </span>
          <span className="min-w-0 flex-1">
            <span className="block text-sm font-semibold">
              {t("backup.restore.fromFile", "Restore from a file…")}
            </span>
            <span className="block truncate text-xs text-muted-foreground">
              {customPath
                ? basename(customPath)
                : t("backup.restore.choose", "Choose a .db backup from another folder or drive")}
            </span>
          </span>
          {customPath && (
            <Check className="h-4 w-4 shrink-0 text-primary-ink" />
          )}
        </button>
        {pickError && <p className="text-sm text-destructive">{pickError}</p>}
      </div>
    </TypeToConfirmDialog>
  );
}

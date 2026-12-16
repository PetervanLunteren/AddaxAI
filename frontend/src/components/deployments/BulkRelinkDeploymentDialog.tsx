/**
 * "Choose folder" dialog for a single group of missing deployments.
 *
 * Opened from a RelinkGroupBanner when the user wants to pick a new
 * folder manually (either because auto-suggest couldn't find one, or
 * they rejected the suggestion). Shows the affected deployments as
 * a friendly list (site name + start date) with per-row checkboxes
 * to exclude individual deployments, then runs bulk-relink on save.
 */

import { t } from "i18next";
import { useEffect, useMemo, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { CheckCircle2, XCircle } from "lucide-react";
import { toast } from "sonner";
import { deploymentsApi } from "../../api/deployments";
import type { BulkRelinkResponse, DeploymentResponse } from "../../api/types";
import {
  leafName,
  replacePrefix,
  type PathItem,
  type PrefixGroup,
} from "../../lib/path-utils";
import { Button } from "../ui/button";
import { Checkbox } from "../ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "../ui/dialog";
import { Label } from "../ui/label";
import { ScrollArea } from "../ui/scroll-area";
import { FolderSelector } from "../analyses/FolderSelector";

export type DeploymentPathItem = PathItem;

interface BulkRelinkDeploymentDialogProps {
  projectId: string;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** The group of broken deployments this dialog acts on. */
  group: PrefixGroup<DeploymentPathItem> | null;
  /** Optional pre-filled "new folder" — usually the backend's auto-suggestion. */
  initialNewParentPath?: string | null;
  /**
   * A relink attempt that already failed elsewhere (the banner's one-click
   * confirm). Shown straight away so the user arrives here with the per-file
   * reasons instead of just "those files don't match", which named neither
   * the file nor whether it was missing or a different size.
   */
  initialResult?: BulkRelinkResponse | null;
  /** Full deployment records keyed by id, for displaying site/date in the preview. */
  deploymentsById: Map<string, DeploymentResponse>;
  /** Site name lookup for display in the preview list. */
  siteNames: Record<string, string>;
}

export function BulkRelinkDeploymentDialog({
  projectId,
  open,
  onOpenChange,
  group,
  initialNewParentPath,
  initialResult,
  deploymentsById,
  siteNames,
}: BulkRelinkDeploymentDialogProps) {
  const queryClient = useQueryClient();

  const [newParentPath, setNewParentPath] = useState<string | null>(null);
  const [excluded, setExcluded] = useState<Set<string>>(new Set());
  const [result, setResult] = useState<BulkRelinkResponse | null>(null);

  // Reset state each time the dialog opens.
  useEffect(() => {
    if (open) {
      setNewParentPath(initialNewParentPath ?? null);
      setExcluded(new Set());
      setResult(initialResult ?? null);
    }
  }, [open, initialNewParentPath, initialResult]);

  const missingLeaf = group ? leafName(group.prefix) : "";

  // Build the replacements for this group, applying exclusions.
  const replacements = useMemo(() => {
    if (!group || !newParentPath || !newParentPath.trim()) return [];
    return group.items
      .filter((item) => !excluded.has(item.id))
      .map((item) => ({
        deployment_id: item.id,
        new_folder_path: replacePrefix(
          item.folder_path,
          group.prefix,
          newParentPath
        ),
      }));
  }, [group, newParentPath, excluded]);

  const bulkRelinkMutation = useMutation({
    mutationFn: () => deploymentsApi.bulkRelink({ replacements }),
    onSuccess: (response) => {
      setResult(response);
      queryClient.invalidateQueries({ queryKey: ["deployments", projectId] });
      queryClient.invalidateQueries({ queryKey: ["deployment-stats", projectId] });

      const successes = response.results.filter((r) => r.success).length;
      const failures = response.results.length - successes;
      if (failures === 0) {
        toast.success(
          t("relink.toast.done", {
            count: successes,
            defaultValue_one: "Reconnected {{count}} deployment",
            defaultValue_other: "Reconnected {{count}} deployments",
          })
        );
      } else if (successes === 0) {
        toast.error(
          t("relink.toast.tryOther", "Those files don't match. Try a different folder.")
        );
      } else {
        toast.warning(
          t("relink.toast.partly", "Reconnected {{successes}} of {{total}}. Some didn't match.", {
            successes,
            total: response.results.length,
          })
        );
      }
    },
  });

  const toggleExcluded = (id: string) => {
    setExcluded((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const canApply =
    !!group &&
    !!newParentPath &&
    newParentPath.trim() !== "" &&
    newParentPath !== group.prefix.replace(/\/$/, "") &&
    replacements.length > 0 &&
    !bulkRelinkMutation.isPending;

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-3xl max-h-[90vh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle>
            {missingLeaf
              ? t("relink.dialog.titleFor", "Find folder for {{folder}}", { folder: missingLeaf })
              : t("relink.dialog.title", "Find folder")}
          </DialogTitle>
          <DialogDescription>
            {t("relink.dialog.description", "Tell us where these files are now. AddaxAI will check a few sample files to make sure it's the right folder before updating anything.")}
          </DialogDescription>
        </DialogHeader>

        {result ? (
          <ResultPanel
            results={result.results}
            deploymentsById={deploymentsById}
            siteNames={siteNames}
          />
        ) : group ? (
          <div className="space-y-4">
            {/* Was / Is-now path stack */}
            <div className="space-y-2">
              <Label>{t("relink.dialog.was", "Was")}</Label>
              <div className="rounded-md border bg-muted/40 px-3 py-2 text-sm text-muted-foreground font-mono break-words">
                {group.prefix}
              </div>
            </div>

            <div className="space-y-2">
              <Label>{t("relink.dialog.isNow", "Is now")}</Label>
              <FolderSelector
                variant="source"
                value={newParentPath}
                onChange={setNewParentPath}
                hideLabel
                hideScanResult
              />
            </div>

            {/* Affected-deployments list: name + date front and center */}
            {newParentPath && (
              <div className="space-y-2">
                <Label>
                  {t("relink.dialog.willUpdate", {
                    selected: replacements.length,
                    count: group.items.length,
                    defaultValue_one: "{{selected}} of {{count}} deployment will be updated",
                    defaultValue_other: "{{selected}} of {{count}} deployments will be updated",
                  })}
                </Label>
                <ScrollArea className="h-60 rounded-md border">
                  <div className="divide-y">
                    {group.items.map((item) => {
                      const dep = deploymentsById.get(item.id);
                      const isExcluded = excluded.has(item.id);
                      const siteName = dep?.site_id
                        ? siteNames[dep.site_id] ?? t("relink.site.unknown", "Unknown site")
                        : t("deployments.site.unknown", "Unknown");
                      const relativeOld = item.folder_path.slice(
                        group.prefix.length
                      );
                      return (
                        <div
                          key={item.id}
                          className="flex items-start gap-3 px-3 py-2"
                        >
                          <Checkbox
                            checked={!isExcluded}
                            onCheckedChange={() => toggleExcluded(item.id)}
                            className="mt-1 shrink-0"
                          />
                          <div className="flex-1 min-w-0 space-y-0.5">
                            <div className="font-medium text-sm">
                              {siteName}
                              {dep?.start_date_local && (
                                <span className="text-muted-foreground font-normal">
                                  {" · "}
                                  {dep.start_date_local}
                                </span>
                              )}
                            </div>
                            {relativeOld && (
                              <div className="font-mono text-xs text-muted-foreground break-all">
                                …/{relativeOld.replace(/^\//, "")}
                              </div>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </ScrollArea>
              </div>
            )}

            {bulkRelinkMutation.isError && (
              <p className="text-sm font-medium text-destructive">
                {t("relink.dialog.failed", "Something went wrong: {{reason}}", {
                  reason:
                    bulkRelinkMutation.error instanceof Error
                      ? bulkRelinkMutation.error.message
                      : String(bulkRelinkMutation.error),
                })}
              </p>
            )}
          </div>
        ) : null}

        <DialogFooter>
          {result ? (
            <>
              {/* Without this the result panel is a dead end: it says
                  "try choosing a different folder" and offers only Done,
                  which closes the dialog. Clearing the result brings the
                  picker back with the rejected path still filled in, so
                  the user can edit it instead of starting over. */}
              {result.results.some((r) => !r.success) && (
                <Button
                  type="button"
                  variant="outline"
                  onClick={() => setResult(null)}
                >
                  {t("relink.result.chooseOther", "Choose another folder")}
                </Button>
              )}
              <Button type="button" onClick={() => onOpenChange(false)}>
                {t("relink.result.done", "Done")}
              </Button>
            </>
          ) : (
            <>
              <Button
                type="button"
                variant="outline"
                onClick={() => onOpenChange(false)}
              >
                {t("common.cancel", "Cancel")}
              </Button>
              <Button
                type="button"
                onClick={() => bulkRelinkMutation.mutate()}
                disabled={!canApply}
              >
                {bulkRelinkMutation.isPending
                  ? t("relink.dialog.checking", "Checking files...")
                  : t("relink.dialog.find", {
                      count: replacements.length,
                      defaultValue_one: "Find {{count}} folder",
                      defaultValue_other: "Find {{count}} folders",
                    })}
              </Button>
            </>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

interface ResultPanelProps {
  results: BulkRelinkResponse["results"];
  deploymentsById: Map<string, DeploymentResponse>;
  siteNames: Record<string, string>;
}

function ResultPanel({ results, deploymentsById, siteNames }: ResultPanelProps) {
  const successes = results.filter((r) => r.success);
  const failures = results.filter((r) => !r.success);

  return (
    <div className="space-y-4">
      {successes.length > 0 && (
        <div
          className="rounded-lg border p-3"
          style={{
            color: "#0f6064",
            backgroundColor: "#0f60641a",
            borderColor: "#0f606433",
          }}
        >
          <div className="flex items-center gap-2 text-sm font-medium">
            <CheckCircle2 className="h-4 w-4" />
            {t("relink.toast.done", {
              count: successes.length,
              defaultValue_one: "Reconnected {{count}} deployment",
              defaultValue_other: "Reconnected {{count}} deployments",
            })}
          </div>
        </div>
      )}

      {failures.length > 0 && (
        <div className="rounded-lg border border-destructive/50 bg-destructive/10 p-3 space-y-2">
          <div className="flex items-center gap-2 text-sm font-medium text-destructive">
            <XCircle className="h-4 w-4" />
            {t("relink.result.failed", {
              count: failures.length,
              defaultValue_one: "{{count}} deployment didn't match",
              defaultValue_other: "{{count}} deployments didn't match",
            })}
          </div>
          <ScrollArea className="max-h-48">
            <div className="space-y-2 text-xs text-destructive/90">
              {failures.map((r) => {
                const dep = deploymentsById.get(r.deployment_id);
                const siteName = dep?.site_id
                  ? siteNames[dep.site_id] ?? t("relink.site.unknown", "Unknown site")
                  : t("deployments.site.unknown", "Unknown");
                return (
                  <div key={r.deployment_id} className="space-y-0.5">
                    <div className="font-medium">
                      {siteName}
                      {dep?.start_date_local && ` · ${dep.start_date_local}`}
                    </div>
                    {r.mismatches.length > 0 && (
                      <>
                        {/* "N sample files didn't match" is wrong when the
                            folder itself was not there: zero files were
                            checked, and the backend logs that case as
                            "1 of 0 sampled file(s)". Name what actually
                            happened instead of counting non-checks. */}
                        <div className="opacity-80">
                          {/* eslint-disable-next-line i18next/no-literal-string -- an error of the backend, always English */}
                          {r.mismatches[0].startsWith("Folder not found")
                            ? t("relink.result.notThere", "That folder wasn't there")
                            : t("relink.result.sampleFiles", {
                                count: r.mismatches.length,
                                defaultValue_one: "{{count}} sample file didn't match",
                                defaultValue_other: "{{count}} sample files didn't match",
                              })}
                        </div>
                        {/* The reasons, not just the count. Each one names
                            the file and says whether it was missing or a
                            different size, which is the only way to tell a
                            wrong folder from a folder whose contents
                            changed. `break-all` because these are absolute
                            paths and the dialog is narrow. */}
                        <ul className="mt-0.5 space-y-0.5 font-mono text-[10px] opacity-80">
                          {r.mismatches.map((m, i) => (
                            <li key={i} className="break-all">
                              {m}
                            </li>
                          ))}
                        </ul>
                      </>
                    )}
                  </div>
                );
              })}
            </div>
          </ScrollArea>
          {/* The second sentence is the one people need. Reconnecting
              matches each photo by its path *relative to* the deployment
              folder, so a folder that moved is fine and a folder whose
              insides were rearranged can never match. Without saying so,
              the reasons above just read as "wrong folder" and the user
              keeps trying folders that cannot work. */}
          <p className="text-xs text-destructive/90">
            {t("relink.result.help", "Try choosing a different folder. If photos have been moved around inside the folder, reconnecting cannot work, and it is easier to add the folder again as a new deployment.")}
          </p>
        </div>
      )}

    </div>
  );
}

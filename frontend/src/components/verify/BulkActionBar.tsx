/**
 * BulkActionBar - floating bar for bulk operations on a selection.
 *
 * Appears when one or more items are selected. Actions: Verify,
 * Unverify (only when the selection holds a verified item), Mark
 * false, Unknown, Match majority, Relabel, Undo, Deselect.
 *
 * Two hosts, one bar. The Detections grid selects boxes and lets the
 * built-in detection API calls run. The Files grid selects files and
 * passes `performAction`, which replaces those calls with its own
 * (mapping the file selection to the files' visible boxes) while the
 * bar stays pixel-identical, so the two grids cannot drift apart.
 *
 * Every built-in call answers with `before`, the undo snapshot, which
 * the success callbacks hand to the host to push on its undo stack.
 */

import { t } from "i18next";
import { useState } from "react";
import { Trans } from "react-i18next";
import { useMutation } from "@tanstack/react-query";
import {
  Ban,
  Check,
  CheckCheck,
  CircleHelp,
  CircleMinus,
  Tag,
  Undo2,
  X,
} from "lucide-react";
import { toast } from "sonner";
import { Button } from "../ui/button";
import { Kbd } from "../ui/kbd";
import { detectionsApi } from "../../api/detections";
import type { BulkResult, UndoSnapshot } from "../../api/types";
import { LabelPicker } from "./LabelPicker";
import { UNDO_KBD } from "./shortcuts";
import type { LabelOption } from "../../hooks/useLabelOptions";

interface BulkActionBarProps {
  selectedIds: Set<string>;
  onDeselectAll: () => void;
  labelOptions: LabelOption[];
  labelOptionsLoading: boolean;
  onActionComplete: () => void;
  onRelabel?: (
    ids: string[],
    label: string | null,
    category: string | undefined,
    displayName: string,
    before: UndoSnapshot,
  ) => void;
  onVerify?: (ids: string[], before: UndoSnapshot) => void;
  /** Take the verified mark off the selection. Labels stay. */
  onUnverify?: (ids: string[], before: UndoSnapshot) => void;
  /** Show the Unverify button: the selection holds a verified item. */
  showUnverify?: boolean;
  onMarkFalse?: (ids: string[], before: UndoSnapshot) => void;
  /** Mark the selection as "unknown" (a real, unidentifiable observation)
   *  and verify, so it leaves the queue but stays countable. */
  onMarkUnknown?: (ids: string[], before: UndoSnapshot) => void;
  /** Relabel the selection to its most common label and verify. The
   *  parent owns the mode-finding + API call because it has the full
   *  detection metadata; this prop just wires the button. */
  onMatchMajority?: (ids: string[]) => void;
  /** Display label of the selection's majority, shown on the
   *  Match-majority button ("Set to Corvus"). Null when the
   *  selection carries no labels, in which case the button hides. */
  majorityLabel?: string | null;
  projectId?: string;
  /** Controlled state for the relabel picker (keyboard shortcut). */
  relabelOpen?: boolean;
  onRelabelOpenChange?: (open: boolean) => void;
  /** Undo the last action: put back what was there before it. Acts on
   *  history, not the current selection. Hidden when the history is
   *  empty. */
  onUndo?: () => void;
  canUndo?: boolean;
  /** When set, replaces the built-in detection API calls: the host runs
   * each action itself and the bar is presentation only. The success
   * callbacks (`onVerify` etc.) are then skipped too - the host already
   * did its own follow-up. */
  performAction?: (action: BulkBarAction) => Promise<void> | void;
  /** False while a track is opened: the person is judging frames, so a
   *  verdict stays on the ids given instead of reaching the whole animal
   *  and its card. The keyboard shortcuts in `LabelsTab` use the same
   *  flag; the bar's buttons must not differ from them. */
  expandTracks?: boolean;
}

/** What the host is asked to run when it owns the actions. */
export type BulkBarAction =
  | "verify"
  | "unverify"
  | "false"
  | "unknown"
  | { relabel: LabelOption };

export function BulkActionBar({
  selectedIds,
  onDeselectAll,
  labelOptions,
  labelOptionsLoading,
  onActionComplete,
  onRelabel,
  onVerify,
  onUnverify,
  showUnverify,
  onMarkFalse,
  onMarkUnknown,
  onMatchMajority,
  majorityLabel,
  projectId,
  relabelOpen: relabelOpenProp,
  onRelabelOpenChange,
  onUndo,
  canUndo,
  performAction,
  expandTracks = true,
}: BulkActionBarProps) {
  const [relabelOpenLocal, setRelabelOpenLocal] = useState(false);
  const relabelOpen = relabelOpenProp ?? relabelOpenLocal;
  const setRelabelOpen = onRelabelOpenChange ?? setRelabelOpenLocal;
  const count = selectedIds.size;
  const ids = Array.from(selectedIds);

  /** Either the host ran it (nothing to hand back) or the built-in call
   *  did, and its `before` goes to the host's success callback. */
  async function run(
    action: BulkBarAction,
    builtin: () => Promise<BulkResult>,
  ): Promise<BulkResult | undefined> {
    if (performAction) {
      await performAction(action);
      return undefined;
    }
    return builtin();
  }

  function finish(
    data: BulkResult | undefined,
    callback: ((ids: string[], before: UndoSnapshot) => void) | undefined,
  ) {
    if (!data) return;
    if (callback) {
      // Parent advances the selection to the next card; don't clear here.
      callback(ids, data.before);
    } else {
      onActionComplete();
      onDeselectAll();
    }
  }

  const verifyMutation = useMutation({
    mutationFn: () => run("verify", () => detectionsApi.bulkVerify(ids, true, expandTracks)),
    onSuccess: (data) => finish(data, onVerify),
    onError: (err: Error) => toast.error(err.message),
  });

  const unverifyMutation = useMutation({
    mutationFn: () => run("unverify", () => detectionsApi.bulkVerify(ids, false, expandTracks)),
    onSuccess: (data) => finish(data, onUnverify),
    onError: (err: Error) => toast.error(err.message),
  });

  const markFalseMutation = useMutation({
    mutationFn: () =>
      run("false", () =>
        // eslint-disable-next-line i18next/no-literal-string -- a stored label
        detectionsApi.bulkRelabel(ids, "false detection", undefined, expandTracks)),
    onSuccess: (data) => finish(data, onMarkFalse),
    onError: (err: Error) => toast.error(err.message),
  });

  // "Unknown" is a real observation (unlike "false detection"): keep the
  // category, just relabel to unknown and verify so it leaves the queue.
  const markUnknownMutation = useMutation({
    mutationFn: () =>
      run("unknown", () => detectionsApi.bulkRelabel(ids, "unknown", undefined, expandTracks)),
    onSuccess: (data) => finish(data, onMarkUnknown),
    onError: (err: Error) => toast.error(err.message),
  });

  const relabelMutation = useMutation({
    mutationFn: (opt: LabelOption) =>
      run({ relabel: opt }, () => detectionsApi.bulkRelabel(ids, opt.label, opt.category, expandTracks)),
    onSuccess: (data, opt) => {
      if (!data) return;
      if (onRelabel) {
        onRelabel(ids, opt.label, opt.category, opt.displayName, data.before);
      } else {
        onActionComplete();
        onDeselectAll();
      }
    },
    onError: (err: Error) => toast.error(err.message),
  });

  if (count === 0) return null;

  return (
    <>
      {/* Gradient blur scrim behind the floating bar, so the grid crops
          fade out under it instead of butting hard against the pill.
          Mirrors the folder-run stepper's blurred Back / Continue bar.
          Non-interactive; the mask fades the blur upward so there's no
          hard blur edge. */}
      <div
        aria-hidden
        className="pointer-events-none fixed inset-x-0 bottom-0 z-40 h-28 bg-gradient-to-t from-background via-background/60 to-transparent backdrop-blur-sm [mask-image:linear-gradient(to_top,black,transparent)] [-webkit-mask-image:linear-gradient(to_top,black,transparent)]"
      />
      <div className="fixed bottom-6 left-1/2 -translate-x-1/2 z-50 w-max max-w-[calc(100vw-2rem)] bg-background/95 backdrop-blur border rounded-xl shadow-lg px-4 py-2.5 flex flex-wrap items-center justify-center gap-3">
      <span className="text-sm font-medium min-w-[80px]">
        {t("labels.bulk.selected", "{{count}} selected", { count })}
      </span>

      <Button
        variant="default"
        size="sm"
        onClick={() => verifyMutation.mutate()}
        disabled={verifyMutation.isPending}
      >
        <Check className="h-4 w-4 mr-1" />
        {t("labels.bulk.verify", "Verify")}
        <Kbd onPrimary>⏎</Kbd>
      </Button>

      {showUnverify && (
        <Button
          variant="outline"
          size="sm"
          onClick={() => unverifyMutation.mutate()}
          disabled={unverifyMutation.isPending}
          title={t("labels.bulk.unverifyHelp", "Take the verified mark off. Labels stay.")}
        >
          <CircleMinus className="h-4 w-4 mr-1" />
          {t("labels.bulk.unverify", "Unverify")}
        </Button>
      )}

      <Button
        variant="outline"
        size="sm"
        onClick={() => markFalseMutation.mutate()}
        disabled={markFalseMutation.isPending}
      >
        <Ban className="h-4 w-4 mr-1" />
        {t("labels.bulk.markFalse", "Mark false")}
        <Kbd>X</Kbd>
      </Button>

      <Button
        variant="outline"
        size="sm"
        onClick={() => markUnknownMutation.mutate()}
        disabled={markUnknownMutation.isPending}
        title={t("labels.bulk.unknownHelp", "Mark as an unidentifiable animal and verify")}
      >
        <CircleHelp className="h-4 w-4 mr-1" />
        {t("labels.bulk.unknown", "Unknown")}
        <Kbd>U</Kbd>
      </Button>

      {onMatchMajority && majorityLabel && (
        <Button
          variant="outline"
          size="sm"
          onClick={() => onMatchMajority(ids)}
          title={t(
            "labels.bulk.setToHelp",
            "Relabel all {{count}} to {{name}} and verify",
            { count, name: majorityLabel },
          )}
        >
          <CheckCheck className="h-4 w-4 mr-1 shrink-0" />
          <span className="truncate max-w-[180px]">
            <Trans
              i18nKey="labels.bulk.setTo"
              defaults="Set to <name/>"
              components={{ name: <span className="capitalize">{majorityLabel}</span> }}
            />
          </span>
          <Kbd>M</Kbd>
        </Button>
      )}

      <div className="relative">
        <Button
          variant="outline"
          size="sm"
          onClick={() => setRelabelOpen(!relabelOpen)}
        >
          <Tag className="h-4 w-4 mr-1" />
          {t("labels.bulk.relabel", "Relabel")}
          <Kbd>R</Kbd>
        </Button>
        <div className="absolute bottom-full mb-2 left-0 z-50">
          <LabelPicker
            value=""
            onSelect={(opt) => {
              relabelMutation.mutate(opt);
            }}
            options={labelOptions}
            isLoading={labelOptionsLoading}
            forceOpen={relabelOpen}
            onOpenChange={(open) => {
              if (!open) setRelabelOpen(false);
            }}
            projectId={projectId}
            headless
          />
        </div>
      </div>

      {onUndo && canUndo && (
        <Button
          variant="outline"
          size="sm"
          onClick={onUndo}
          title={t("labels.bulk.undoHelp", "Undo the last action")}
        >
          <Undo2 className="h-4 w-4 mr-1" />
          {t("labels.bulk.undo", "Undo")}
          <Kbd>
            {UNDO_KBD}
          </Kbd>
        </Button>
      )}

      <Button
        variant="outline"
        size="sm"
        className="w-9 px-0"
        onClick={onDeselectAll}
        title={t("labels.bulk.deselectHelp", "Deselect (Esc)")}
        aria-label={t("labels.bulk.deselect", "Deselect")}
      >
        <X className="h-4 w-4" />
      </Button>
      </div>
    </>
  );
}

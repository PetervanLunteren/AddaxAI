/**
 * Keyboard shortcuts popover for the Labels page, both tabs.
 *
 * Renders its own toolbar icon trigger (Keyboard) so it sits inline
 * with the other utility icons in the verify toolbar. Takes the list of
 * shortcuts to show, because Detections and Files have different ones,
 * and renders the user-configurable number-key label slots alongside.
 * Both tabs pass them: the Files grid answers the same keys, and a
 * keypad user who works there could not find where to set them.
 *
 * Each list holds the grid's keys and then its viewer's, so every key a
 * person can press on the tab is in one place; the buttons that have a
 * key also show it. One row per key.
 */

import { t } from "i18next";
import { Keyboard } from "lucide-react";
import { Trans } from "react-i18next";

import { Popover, PopoverContent, PopoverTrigger } from "../ui/popover";
import { VERIFY_TOOLBAR_ICON_CLASS } from "./VerifyToolbar";
import { LabelPicker } from "./LabelPicker";
import { RemoveQuickLabelText } from "./QuickLabelButtons";
import type { LabelOption } from "../../hooks/useLabelOptions";
import { SHORTCUT_SLOTS } from "../../hooks/useShortcutLabels";
import { withoutSlot } from "../../lib/shortcut-slots";
import type { Shortcut } from "./shortcuts";

interface LabelSlots {
  shortcutLabels: Record<number, LabelOption>;
  onShortcutLabelsChange: (
    updater: (prev: Record<number, LabelOption>) => Record<number, LabelOption>,
  ) => void;
  labelOptions: LabelOption[];
  labelOptionsLoading: boolean;
  projectId: string;
}

interface LabelsKeyboardPopoverProps {
  shortcuts: readonly Shortcut[];
  /** The configurable number-key label slots. Omitted by tabs without labels. */
  labelSlots?: LabelSlots;
}

/** One key of a shortcut list, the same chip in every list (the Labels
 *  popovers and the Counts modal's). Wide enough for the longest key,
 *  "Tab / Shift + Tab". */
export function ShortcutKey({ keys }: { keys: string }) {
  const parts = keys.split("+").map((p) => p.trim());
  return (
    <code className="bg-muted text-muted-foreground px-1.5 py-0.5 rounded text-[11px] min-w-32 shrink-0 text-center whitespace-nowrap">
      {parts.map((part, i) => (
        <span key={i}>
          {part}
          {i < parts.length - 1 && <span className="text-muted-foreground/60"> + </span>}
        </span>
      ))}
    </code>
  );
}

export function LabelsKeyboardPopover({
  shortcuts,
  labelSlots,
}: LabelsKeyboardPopoverProps) {
  return (
    <Popover>
      <PopoverTrigger asChild>
        <button
          type="button"
          title={t("shortcuts.list.title", "Keyboard shortcuts")}
          aria-label={t("shortcuts.list.title", "Keyboard shortcuts")}
          className={VERIFY_TOOLBAR_ICON_CLASS}
        >
          <Keyboard className="h-4 w-4" />
        </button>
      </PopoverTrigger>
      {/* Capped at the room Radix measures below the trigger, and
          scrolling past it: the Files list is taller than a laptop
          screen leaves, and its last rows used to sit off the bottom. */}
      <PopoverContent
        align="end"
        className="scroll-shade w-auto max-h-[var(--radix-popover-content-available-height)] overflow-y-auto px-4 py-3"
      >
        <div className="flex gap-8">
          <div>
            {shortcuts.map(([key, action], i) => (
              <div key={i} className="flex items-center text-xs gap-3 h-7">
                <ShortcutKey keys={key} />
                <span>{action}</span>
              </div>
            ))}
          </div>
          {labelSlots && (
            <div>
              {SHORTCUT_SLOTS.map((n) => (
                <div key={n} className="flex items-center text-xs gap-3 h-7">
                  <ShortcutKey keys={String(n)} />
                  <Trans
                    i18nKey="shortcuts.list.changeTo"
                    defaults="Change selected to <label/>"
                    components={{
                      label: (
                        <LabelPicker
                          value={labelSlots.shortcutLabels[n]?.value ?? null}
                          onSelect={(option) =>
                            labelSlots.onShortcutLabelsChange((prev) => ({
                              ...prev,
                              [n]: option,
                            }))
                          }
                          removeAction={
                            labelSlots.shortcutLabels[n]
                              ? {
                                  label: <RemoveQuickLabelText slot={n} />,
                                  onSelect: () =>
                                    labelSlots.onShortcutLabelsChange((prev) => withoutSlot(prev, n)),
                                }
                              : undefined
                          }
                          options={labelSlots.labelOptions}
                          isLoading={labelSlots.labelOptionsLoading}
                          projectId={labelSlots.projectId}
                        />
                      ),
                    }}
                  />
                </div>
              ))}
            </div>
          )}
        </div>
      </PopoverContent>
    </Popover>
  );
}

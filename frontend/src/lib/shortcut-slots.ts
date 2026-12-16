/**
 * Pure helpers for the quick-label slots (`hooks/useShortcutLabels`).
 * Kept apart from the hook so they can be tested without the API client.
 */

import type { LabelOption } from "../hooks/useLabelOptions";
import { className } from "./class-name";

/** A slot is saved with the name it had on screen. A detector class (no
 *  label) is a word of the app, so it is named again in today's language. */
export function withCurrentName(option: LabelOption): LabelOption {
  return option.label === null
    ? { ...option, displayName: className(option.value) }
    : option;
}

/** The slots without one key. The other keys keep their numbers: a
 *  person's fingers know them. */
export function withoutSlot<T>(labels: Record<number, T>, slot: number): Record<number, T> {
  const next = { ...labels };
  delete next[slot];
  return next;
}

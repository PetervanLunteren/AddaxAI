/**
 * Independence-interval picker: a preset dropdown that switches to a free
 * minutes input when "Custom" is chosen. Mirrors BatchSizeRow's dropdown↔input
 * behaviour.
 *
 * The value is an integer number of SECONDS (the DB column is an integer), but
 * the custom input is in MINUTES and accepts decimals (2.5 minutes). The
 * entered minutes are rounded to whole seconds and raised to the two-minute
 * minimum.
 *
 * Unlike BatchSizeRow (where mode is derived purely from null-vs-int and can
 * never collide), a custom seconds value can equal a preset (e.g. 30 min =
 * 1800 = the 30-minute preset). So mode is kept as explicit state: it is
 * forced to Custom one-way when a non-preset value arrives from outside, and
 * never forced back to preset, so typing a preset-equal value while in Custom
 * does not snap the input shut.
 *
 * Single source of truth used by SettingsPage (persistent project setting) and
 * FolderRunModelStep (one-shot run setting).
 */

import { t } from "i18next";
import { useEffect, useState } from "react";

import { minutesToIntervalSeconds } from "../../lib/independence-interval";
import { Input } from "../ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "../ui/select";

const presetLabel = (minutes: number): string =>
  t("analyses.interval.minutes", {
    count: minutes,
    defaultValue_one: "{{count}} minute",
    defaultValue_other: "{{count}} minutes",
  });

// Preset intervals in seconds. "Custom" is appended in the UI. Nothing
// below two minutes: it would do the same as Disabled
// (lib/independence-interval.ts).
const PRESETS: { value: number; label: string }[] = [
  { value: 0, label: t("analyses.interval.disabled", "Disabled") },
  { value: 300, label: presetLabel(5) },
  { value: 900, label: presetLabel(15) },
  { value: 1800, label: presetLabel(30) },
  { value: 3600, label: presetLabel(60) },
];
const PRESET_SECONDS = new Set(PRESETS.map((p) => p.value));
const CUSTOM = "custom";

/** Seconds → a tidy minutes string (no trailing zeros). */
function secondsToMinutes(seconds: number): string {
  if (seconds % 60 === 0) return String(seconds / 60);
  return String(Number((seconds / 60).toFixed(4)));
}

interface IntervalControlProps {
  /** Current interval in seconds. */
  value: number;
  /** Called with the new interval in seconds. */
  onChange: (seconds: number) => void;
}

export function IntervalControl({ value, onChange }: IntervalControlProps) {
  const [mode, setMode] = useState<"preset" | "custom">(
    PRESET_SECONDS.has(value) ? "preset" : "custom",
  );
  // Local text for the minutes input so decimals can be typed without the
  // seconds round-trip clobbering in-progress input (e.g. "2.").
  const [minutesText, setMinutesText] = useState(() => secondsToMinutes(value));

  // A non-preset value arriving from outside (project load / sticky restore)
  // forces Custom. One-way: never forces back to preset.
  useEffect(() => {
    if (!PRESET_SECONDS.has(value)) setMode("custom");
  }, [value]);

  // Sync the minutes text from the seconds value on external changes, but skip
  // when the current text already represents this value (don't clobber typing).
  useEffect(() => {
    if (minutesToIntervalSeconds(minutesText) !== value) {
      setMinutesText(secondsToMinutes(value));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value]);

  return (
    <div className="flex gap-2">
      <Select
        key={mode === "custom" ? CUSTOM : String(value)}
        value={mode === "custom" ? CUSTOM : String(value)}
        onValueChange={(v) => {
          if (v === CUSTOM) {
            setMode("custom");
          } else {
            setMode("preset");
            onChange(parseInt(v, 10));
          }
        }}
      >
        <SelectTrigger className={mode === "custom" ? "w-auto min-w-[150px] shrink-0" : ""}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {PRESETS.map((p) => (
            <SelectItem key={p.value} value={String(p.value)}>
              {p.label}
            </SelectItem>
          ))}
          <SelectItem value={CUSTOM}>{t("analyses.setting.custom", "Custom")}</SelectItem>
        </SelectContent>
      </Select>
      {mode === "custom" && (
        <div className="flex flex-1 items-center gap-2">
          <Input
            type="number"
            min={0}
            step={0.5}
            className="flex-1"
            value={minutesText}
            onChange={(e) => {
              setMinutesText(e.target.value);
              onChange(minutesToIntervalSeconds(e.target.value));
            }}
            // The box shows what was typed while typing ("1" on the way to
            // "15"); on leaving it shows what is stored, so a value below
            // the minimum reads as the two minutes it became.
            onBlur={() => {
              const seconds = minutesToIntervalSeconds(minutesText);
              if (seconds !== value) onChange(seconds);
              setMinutesText(secondsToMinutes(seconds));
            }}
          />
          <span className="text-sm text-muted-foreground">{t("analyses.interval.unit", "minutes")}</span>
        </div>
      )}
    </div>
  );
}

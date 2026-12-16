/**
 * Schema-driven control bar, for a page whose filters are all plain
 * fields: search, select, multi-select, dates.
 *
 * The page declares its filters as a `fields` array and this component
 * draws them in a `ControlBar`, with their chips. It does NOT fetch any
 * data: option lists are passed in via props so each page controls its
 * own data sources. A page with a control that is none of these kinds
 * uses `ControlBar` directly.
 */

import { t } from "i18next";
import { Search } from "lucide-react";

import type { FilterChip } from "../../lib/filter-chips";
import { ControlBar, ControlField } from "./control-bar";
import { DateRangePicker } from "./date-range-picker";
import { Input } from "./input";
import { MultiSelect, type MultiSelectOption } from "./multi-select";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "./select";

// Filter values are loose key/string maps. Multi-selects are string[].
export type FilterValues = Record<string, string | string[] | undefined>;

type FieldBase = {
  /** Key into the filter values object. */
  key: string;
  /** Display label (used both above the control and in chips). */
  label: string;
};

export type FilterFieldDef =
  | (FieldBase & {
      kind: "search";
      placeholder?: string;
    })
  | (FieldBase & {
      kind: "multi-select";
      options: MultiSelectOption[];
      placeholder?: string;
      /** "3 sites", on the control and in the chip. */
      summary: (count: number) => string;
    })
  | (FieldBase & {
      kind: "date";
      min?: string;
      max?: string;
    })
  | (FieldBase & {
      // Two-key date range. The single `key` on the base is the FROM key;
      // toKey is the TO key. Both store ISO date strings (YYYY-MM-DD).
      kind: "date_range";
      toKey: string;
      min?: string;
      max?: string;
    })
  | (FieldBase & {
      kind: "select";
      options: { value: string; label: string }[];
      placeholder?: string;
      /**
       * When set, a value equal to `defaultValue` is treated as "not
       * filtering" — the select shows that option as selected
       * (not a grey placeholder), but no chip appears in the chip
       * row and clearing all filters resets to this value rather
       * than to undefined. Useful for fields where the "default"
       * state is itself a meaningful, non-empty value (e.g. a
       * taxonomic rank's "Most specific" mode).
       */
      defaultValue?: string;
    });

interface FilterBarProps {
  /** Current filter values, controlled by parent. */
  value: FilterValues;
  /** Called when any filter changes. Parent persists / drives queries. */
  onChange: (next: FilterValues) => void;
  /** Filter definitions, in the order of the bar. */
  fields: FilterFieldDef[];
}

const DATE_INPUT_CLASSES =
  /* eslint-disable-next-line no-restricted-syntax -- class names */
  "flex h-9 w-full rounded-md border border-input bg-background px-3 py-1 text-sm shadow-sm transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring [&::-webkit-date-and-time-value]:text-left [&::-webkit-calendar-picker-indicator]:absolute [&::-webkit-calendar-picker-indicator]:right-3 relative";

/** Set or remove a key on the filter object based on whether the value is "empty". */
function setField(
  value: FilterValues,
  key: string,
  next: string | string[] | undefined
): FilterValues {
  const cleared =
    next === undefined ||
    next === "" ||
    (Array.isArray(next) && next.length === 0);
  const out = { ...value };
  if (cleared) {
    delete out[key];
  } else {
    out[key] = next;
  }
  return out;
}

/** Whether the field has a non-empty value in the current filter object. */
function hasValue(value: FilterValues, key: string): boolean {
  const v = value[key];
  if (v === undefined || v === "") return false;
  if (Array.isArray(v) && v.length === 0) return false;
  return true;
}

/** Whether a field has any value set, accounting for date_range's two keys. */
function fieldHasValue(value: FilterValues, field: FilterFieldDef): boolean {
  if (field.kind === "date_range") {
    return hasValue(value, field.key) || hasValue(value, field.toKey);
  }
  // Select fields can declare a non-empty defaultValue; sitting at the
  // default isn't a "filter" and shouldn't surface as a chip.
  if (field.kind === "select" && field.defaultValue !== undefined) {
    return hasValue(value, field.key) && value[field.key] !== field.defaultValue;
  }
  return hasValue(value, field.key);
}

export function FilterBar({ value, onChange, fields }: FilterBarProps) {
  // Helpers for chip option-label lookups (for multi-select chips)
  const optionLabel = (field: FilterFieldDef, val: string): string => {
    if (field.kind === "multi-select" || field.kind === "select") {
      return field.options.find((o) => o.value === val)?.label ?? val;
    }
    return val;
  };

  // Build the chips array for the bottom row
  const chips: FilterChip[] = [];
  for (const field of fields) {
    if (!fieldHasValue(value, field)) continue;
    const v = value[field.key];

    if (field.kind === "search") {
      chips.push({
        key: `${field.key}`,
        label: `${field.label}: ${v}`,
        onRemove: () => onChange(setField(value, field.key, undefined)),
      });
      continue;
    }

    if (field.kind === "date") {
      chips.push({
        key: `${field.key}`,
        label: `${field.label}: ${v}`,
        onRemove: () => onChange(setField(value, field.key, undefined)),
      });
      continue;
    }

    if (field.kind === "date_range") {
      const from = value[field.key] as string | undefined;
      const to = value[field.toKey] as string | undefined;
      if (from || to) {
        const summary = from && to ? `${from} – ${to}` : from || to;
        chips.push({
          key: `${field.key}`,
          label: `${field.label}: ${summary}`,
          onRemove: () => {
            const next = setField(value, field.key, undefined);
            onChange(setField(next, field.toKey, undefined));
          },
        });
      }
      continue;
    }

    if (field.kind === "select") {
      chips.push({
        key: `${field.key}`,
        label: `${field.label}: ${optionLabel(field, v as string)}`,
        onRemove: () => onChange(setField(value, field.key, undefined)),
      });
      continue;
    }

    if (field.kind === "multi-select") {
      const arr = (v as string[]) ?? [];
      if (arr.length <= 2) {
        for (const item of arr) {
          chips.push({
            key: `${field.key}-${item}`,
            label: `${field.label}: ${optionLabel(field, item)}`,
            onRemove: () =>
              onChange(setField(value, field.key, arr.filter((x) => x !== item))),
          });
        }
      } else {
        chips.push({
          key: `${field.key}`,
          label: field.summary(arr.length),
          onRemove: () => onChange(setField(value, field.key, undefined)),
        });
      }
    }
  }

  // Select fields with a defaultValue go back to it, so the dropdown
  // still shows the right "implicit" selection after Clear all.
  const clearAll = () => {
    const reset: FilterValues = {};
    for (const f of fields) {
      if (f.kind === "select" && f.defaultValue !== undefined) {
        reset[f.key] = f.defaultValue;
      }
    }
    onChange(reset);
  };

  return (
    <ControlBar chips={chips} onClearAll={clearAll}>
      {fields.map((field) => (
        <ControlField key={field.key} label={field.label}>
          {field.kind === "search" && (
            <div className="relative">
              <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" />
              <Input
                placeholder={field.placeholder ?? t("filterBar.search", "Search...")}
                value={(value[field.key] as string | undefined) ?? ""}
                onChange={(e) =>
                  onChange(setField(value, field.key, e.target.value))
                }
                className="pl-9 h-9"
              />
            </div>
          )}
          {field.kind === "multi-select" && (
            <MultiSelect
              options={field.options}
              value={(value[field.key] as string[] | undefined) ?? []}
              onChange={(v) =>
                onChange(setField(value, field.key, v))
              }
              placeholder={field.placeholder ?? t("filterBar.all", "All")}
              searchPlaceholder={t("filterBar.search", "Search...")}
              summary={field.summary}
            />
          )}
          {field.kind === "date" && (
            <input
              type="date"
              className={DATE_INPUT_CLASSES}
              value={(value[field.key] as string | undefined) ?? ""}
              min={field.min}
              max={field.max}
              onChange={(e) =>
                onChange(setField(value, field.key, e.target.value))
              }
            />
          )}
          {field.kind === "date_range" && (
            <DateRangePicker
              from={(value[field.key] as string | undefined) ?? null}
              to={(value[field.toKey] as string | undefined) ?? null}
              onChange={({ from, to }) => {
                const next = setField(value, field.key, from);
                onChange(setField(next, field.toKey, to));
              }}
              minDate={field.min}
              maxDate={field.max}
            />
          )}
          {field.kind === "select" && (
            <Select
              value={(value[field.key] as string | undefined) ?? ""}
              onValueChange={(v) =>
                onChange(setField(value, field.key, v))
              }
            >
              <SelectTrigger size="bar">
                <SelectValue placeholder={field.placeholder ?? t("filterBar.select", "Select...")} />
              </SelectTrigger>
              <SelectContent>
                {field.options.map((opt) => (
                  <SelectItem key={opt.value} value={opt.value}>
                    {opt.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          )}
        </ControlField>
      ))}
    </ControlBar>
  );
}

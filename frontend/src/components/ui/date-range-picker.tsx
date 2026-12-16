/**
 * DateRangePicker — single trigger button + popover with a two-month
 * react-day-picker calendar in range mode.
 *
 * Shared by every filter bar in the app so the date-range UX stays
 * consistent across pages. Dates are exchanged with the
 * caller as ISO date strings (YYYY-MM-DD); rendering uses date-fns to
 * format the trigger label.
 */

import { t } from "i18next";
import { useState } from "react";
import { formatLocale } from "../../lib/locale";
import { format, parseISO } from "date-fns";

import { Button } from "./button";
import { Calendar } from "./calendar";
import { Popover, PopoverContent, PopoverTrigger } from "./popover";

interface DateRangePickerProps {
  /** ISO date string (YYYY-MM-DD), or null/undefined when unset. */
  from: string | null | undefined;
  to: string | null | undefined;
  onChange: (range: {
    from: string | undefined;
    to: string | undefined;
  }) => void;
  /** Optional bounds shown by the calendar (also ISO date strings). */
  minDate?: string | null;
  maxDate?: string | null;
  /** Label shown when no dates are picked. Defaults to "All dates". */
  placeholder?: string;
  /** Trigger button height; defaults to h-9 to match other shadcn inputs. */
  className?: string;
}

const shortDate = (date: Date): string =>
  date.toLocaleDateString(formatLocale(), { day: "numeric", month: "short", year: "numeric" });

export function DateRangePicker({
  from,
  to,
  onChange,
  minDate,
  maxDate,
  placeholder = t("dateRange.all", "All dates"),
  className,
}: DateRangePickerProps) {
  const [open, setOpen] = useState(false);

  const range = {
    from: from ? parseISO(from) : undefined,
    to: to ? parseISO(to) : undefined,
  };
  const startMonth = minDate ? parseISO(minDate.slice(0, 10)) : undefined;
  const endMonth = maxDate ? parseISO(maxDate.slice(0, 10)) : undefined;

  const label = range.from
    ? range.to
      ? `${shortDate(range.from)} – ${shortDate(range.to)}`
      : shortDate(range.from)
    : placeholder;

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button
          variant="outline"
          size="sm"
          className={
            className ??
            "w-full h-9 justify-start text-sm font-normal"
          }
        >
          <span className="truncate">{label}</span>
        </Button>
      </PopoverTrigger>
      <PopoverContent className="w-auto p-0" align="start">
        <Calendar
          mode="range"
          selected={range}
          onSelect={(picked) => {
            onChange({
              from: picked?.from ? format(picked.from, "yyyy-MM-dd") : undefined,
              to: picked?.to ? format(picked.to, "yyyy-MM-dd") : undefined,
            });
          }}
          numberOfMonths={2}
          defaultMonth={range.from ?? endMonth}
          startMonth={startMonth}
          endMonth={endMonth}
        />
        {(from || to) && (
          <div className="flex justify-end p-2 border-t">
            <Button
              variant="ghost"
              size="sm"
              onClick={() => onChange({ from: undefined, to: undefined })}
            >
              {t("common.clear", "Clear")}
            </Button>
          </div>
        )}
      </PopoverContent>
    </Popover>
  );
}

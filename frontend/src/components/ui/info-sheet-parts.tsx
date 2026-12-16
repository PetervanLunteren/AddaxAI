/**
 * Shared primitives for the deployment / site info sheets.
 *
 * Both sheets use the same `Section` + `Row` layout under
 * `SheetHeader`, and a common "n/a" placeholder for optional values.
 * Extracted so the two components stay visually identical as they
 * evolve.
 */

import { Check, Copy } from "lucide-react";
import { useState } from "react";
import { t } from "i18next";

import type { ClassCounts } from "../../api/types";
import { className } from "../../lib/class-name";
import { formatDecimals, formatNumber } from "../../lib/numbers";

export function Section({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <div className="space-y-2">
      <h3 className="text-sm font-semibold">{title}</h3>
      <dl className="space-y-1.5">{children}</dl>
    </div>
  );
}

export function Row({
  label,
  value,
}: {
  label: string;
  value: React.ReactNode;
}) {
  return (
    <div className="grid grid-cols-[minmax(10rem,auto)_1fr] gap-x-4 text-sm">
      <dt className="text-muted-foreground">{label}</dt>
      <dd className="break-words">{value}</dd>
    </div>
  );
}

/**
 * What a deployment or site holds, per detector class and by the class's
 * own name: "Fish" on a fish project, "Animal", "Person" and "Vehicle"
 * on a camera trap one. Only the classes that were found, then Empty.
 */
export function ObservationCategoriesSection({
  categories,
}: {
  categories: ClassCounts;
}) {
  return (
    <Section title={t("infoSheet.categories.title", "Observation categories")}>
      {Object.entries(categories.classes).map(([name, count]) => (
        <Row key={name} label={className(name)} value={formatNumber(count)} />
      ))}
      <Row label={t("common.empty", "Empty")} value={formatNumber(categories.empty)} />
    </Section>
  );
}

export function NotSet() {
  return <span className="italic text-muted-foreground">{t("common.notAvailable", "n/a")}</span>;
}

/**
 * Monospace ID with a one-click copy button. The icon flips to a
 * checkmark for ~1.4 s on success; silent on failure (rare: non-HTTPS
 * contexts in some browsers).
 */
export function IdWithCopy({ value }: { value: string }) {
  const [justCopied, setJustCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(value);
      setJustCopied(true);
      setTimeout(() => setJustCopied(false), 1400);
    } catch {
      /* ignore; the missing checkmark is the user's cue */
    }
  };
  return (
    <div className="flex items-center gap-2">
      <code className="break-all rounded-sm bg-muted px-1.5 py-0.5 font-mono text-xs">
        {value}
      </code>
      <button
        type="button"
        onClick={copy}
        title={t("infoSheet.id.copy", "Copy ID")}
        aria-label={t("infoSheet.id.copy", "Copy ID")}
        className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-sm text-muted-foreground hover:bg-accent hover:text-accent-foreground"
      >
        {justCopied ? (
          <Check className="h-3.5 w-3.5" />
        ) : (
          <Copy className="h-3.5 w-3.5" />
        )}
      </button>
    </div>
  );
}

/** Human-readable byte size. 0 renders as "0 B". */
export function formatBytes(bytes: number): string {
  if (bytes === 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  let n = bytes;
  while (n >= 1024 && i < units.length - 1) {
    n /= 1024;
    i += 1;
  }
  return `${formatDecimals(n, n < 10 && i > 0 ? 1 : 0)} ${units[i]}`;
}

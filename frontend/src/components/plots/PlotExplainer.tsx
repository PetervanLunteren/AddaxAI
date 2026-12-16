/**
 * Reusable "About this view" section for pages under /insights.
 *
 * Every plot page drops this in at the bottom, below the chart and
 * footer, with two sections: what it shows and how it is computed.
 * A page whose method rests on published work adds its references.
 * Nothing else: the fixed structure keeps the UX predictable across
 * plots, so a user who has read one knows where to look on the next.
 *
 * Collapse state is persisted in localStorage (not sessionStorage)
 * because it's a learned UX preference — "I've read this, hide it
 * next time" — not per-session intent like the auto-pick species.
 * Default state is collapsed; users opt in to read the science.
 */

import { t } from "i18next";
import { useState } from "react";
import { ChevronRight, ExternalLink } from "lucide-react";

import { cn } from "../../lib/utils";

export interface PlotReference {
  /** Full citation text, author-year-title-journal style. */
  citation: string;
  /** Optional DOI or journal URL for a "→" link icon. */
  url?: string;
}

interface PlotExplainerProps {
  /** Stable identifier used for the localStorage persistence key. */
  plotKey: string;
  /** "What does the user see on the plot?" Plain language, no jargon. */
  what: React.ReactNode;
  /** "How is it computed?" Method summary + key parameters. */
  how: React.ReactNode;
  /** Scientific references backing the plot's methods and defaults. */
  references?: PlotReference[];
}

const STORAGE_PREFIX = "addaxai:plots:";

function readStoredExpanded(plotKey: string): boolean {
  try {
    // eslint-disable-next-line i18next/no-literal-string -- a storage key
    const saved = localStorage.getItem(`${STORAGE_PREFIX}${plotKey}:explainer-expanded`);
    if (saved === null) return false;
    return saved === "true";
  } catch {
    return false;
  }
}

function writeStoredExpanded(plotKey: string, expanded: boolean): void {
  try {
    localStorage.setItem(
      // eslint-disable-next-line i18next/no-literal-string -- a storage key
      `${STORAGE_PREFIX}${plotKey}:explainer-expanded`,
      String(expanded),
    );
  } catch {
    /* ignore */
  }
}

interface SectionProps {
  title: string;
  children: React.ReactNode;
}

function Section({ title, children }: SectionProps) {
  return (
    <div className="space-y-2">
      <h3 className="text-sm font-semibold text-foreground">{title}</h3>
      <div className="space-y-2 text-sm text-muted-foreground">{children}</div>
    </div>
  );
}

export function PlotExplainer({
  plotKey,
  what,
  how,
  references,
}: PlotExplainerProps) {
  const [expanded, setExpanded] = useState<boolean>(() => readStoredExpanded(plotKey));

  const toggle = () => {
    const next = !expanded;
    setExpanded(next);
    writeStoredExpanded(plotKey, next);
  };

  return (
    <section className="rounded-lg border bg-card">
      <button
        type="button"
        onClick={toggle}
        aria-expanded={expanded}
        className="flex w-full items-center gap-2 rounded-lg px-4 py-3 text-left text-sm font-medium hover:bg-accent"
      >
        <ChevronRight
          className={cn(
            "h-4 w-4 shrink-0 opacity-60 transition-transform",
            expanded && "rotate-90",
          )}
        />
        <span>{t("plots.explainer.title", "About this view")}</span>
      </button>

      {expanded && (
        <div className="space-y-6 border-t px-4 py-4">
          <Section title={t("plots.explainer.what", "What it shows")}>{what}</Section>
          <Section title={t("plots.explainer.how", "How it's computed")}>{how}</Section>

          {references && references.length > 0 && (
            <Section title={t("plots.explainer.references", "References")}>
              <ol className="list-decimal space-y-2 pl-5">
                {references.map((ref) => (
                  <li key={ref.citation} className="leading-snug">
                    {ref.citation}
                    {ref.url && (
                      <>
                        {" "}
                        <a
                          href={ref.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-0.5 text-primary hover:underline"
                        >
                          <ExternalLink className="h-3 w-3" />
                        </a>
                      </>
                    )}
                  </li>
                ))}
              </ol>
            </Section>
          )}
        </div>
      )}
    </section>
  );
}

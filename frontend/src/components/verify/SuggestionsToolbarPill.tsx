/**
 * SuggestionsToolbarPill: the way into the suggestions review.
 *
 * Lives inside the Labels VerifyToolbar. Reads the cohort count (sum of
 * cohort sizes) from the cohorts endpoint and offers a Review button.
 * The count is for the scope, the sites and dates in the filter bar
 * (`lib/label-scope.ts`), the same pool the review then searches.
 * The review itself is a focused view with its own bar and way back
 * (`FocusedViewBar`), and the toolbar is hidden while it is open, so
 * this pill only ever offers the way in.
 *
 * Renders nothing when there are no suggestions to review, so the
 * toolbar stays compact in the common case where the dataset is clean
 * or the user has finished reviewing.
 */

import { t } from "i18next";
import { useQuery } from "@tanstack/react-query";
import { Trans } from "react-i18next";
import { Sparkles } from "lucide-react";

import { labelsApi } from "../../api/labels";
import type { LabelScope } from "../../lib/label-scope";
import { Button } from "../ui/button";

interface SuggestionsToolbarPillProps {
  projectId: string;
  /** Sites and dates the suggestions are looked for in. */
  scope: LabelScope;
  onEnter: () => void;
}

export function SuggestionsToolbarPill({
  projectId,
  scope,
  onEnter,
}: SuggestionsToolbarPillProps) {
  const { data } = useQuery({
    // Invalidated by its ["cohorts", projectId] prefix, whatever the scope.
    queryKey: ["cohorts", projectId, scope],
    // React Query aborts the signal when the badge leaves the page mid-run,
    // which closes the request and stops the backend's subprocess.
    queryFn: ({ signal }) => labelsApi.cohorts(projectId, scope, signal),
    // The same expensive ML pass that powers the suggestions sort.
    // Cache for 5 minutes so the toolbar doesn't re-fetch as the user
    // moves around the page; bulk-relabel invalidates the key.
    staleTime: 5 * 60_000,
  });

  const total = (data?.cohorts ?? []).reduce((sum, c) => sum + c.count, 0);

  if (total === 0) return null;

  return (
    <div className="flex items-center gap-2 rounded-md border border-border bg-muted/30 px-2 py-1 text-xs">
      <Sparkles className="h-3.5 w-3.5 text-muted-foreground" />
      <span className="text-muted-foreground">
        <Trans
          i18nKey="labels.suggestions.count"
          defaults="<number>{{count}}</number> suggestions"
          count={total}
          tOptions={{
            defaultValue_one: "<number>{{count}}</number> suggestion",
            defaultValue_other: "<number>{{count}}</number> suggestions",
          }}
          components={{ number: <span className="font-medium text-foreground" /> }}
        />
      </span>
      <Button
        type="button"
        variant="default"
        size="sm"
        onClick={onEnter}
        className="min-h-6 py-0.5 px-2 text-xs"
      >
        {t("labels.suggestions.review", "Review")}
      </Button>
    </div>
  );
}

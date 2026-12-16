/**
 * The label filter control, one for every page that filters by label:
 * Labels and Counts, the Map, and the dashboard's Explore tab.
 *
 * It owns everything those pages used to repeat around the shared tree
 * modal: the tree (from the filter options, one request per project that
 * every page shares), the counts under the page's filters (their own
 * request, which a filter change refetches without the tree), the trigger
 * button, the rule that everything ticked means no filter, and the flat
 * list for projects without a taxonomy tree. The page only holds the
 * value.
 */

import { t } from "i18next";
import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";

import {
  sequencesApi,
  type LabelCountUnit,
  type LabelTreeScope,
} from "../../api/sequences";
import { collectLiveLeafIds, withCounts } from "../../lib/taxonomy-utils";
import { speciesLabelMap } from "../../lib/species-name-mode";
import { Button } from "../ui/button";
import { MultiSelect } from "../ui/multi-select";
import { LabelFilterModal } from "./LabelFilterModal";

interface LabelFilterFieldProps {
  projectId: string;
  /** Picked labels; undefined means no filter (every label). */
  value: string[] | undefined;
  onChange: (labels: string[] | undefined) => void;
  /** Unit the tree's counts are in; the Labels page varies it per tab. */
  countBy?: LabelCountUnit;
  /** The page's other active filters: the count beside a label is what
   *  the page shows with that label ticked alone. */
  scope?: LabelTreeScope;
}

const labelCount = (count: number) =>
  t("common.labelCount", {
    count,
    defaultValue_one: "{{count}} label",
    defaultValue_other: "{{count}} labels",
  });

export function LabelFilterField({
  projectId,
  value,
  onChange,
  countBy = "sequence",
  scope,
}: LabelFilterFieldProps) {
  const [open, setOpen] = useState(false);

  // The tree, and the display names in the user's common/scientific
  // setting (the same map the filter chips use, so the button and the
  // chip beside it agree). Also the options of the flat list for
  // projects without a tree.
  const { data: filterOptions } = useQuery({
    queryKey: ["sequence-filter-options", projectId],
    queryFn: () => sequencesApi.getFilterOptions(projectId),
    enabled: !!projectId,
  });
  const shape = filterOptions?.label_tree ?? null;
  const names = useMemo(
    () => (filterOptions ? speciesLabelMap(filterOptions) : {}),
    [filterOptions],
  );
  // The counts follow the page's filters. Until they arrive the tree can
  // be used already: it says "counting…" and every leaf can be ticked.
  // When they land, a label the filters leave nothing of turns grey.
  const { data: labelCounts } = useQuery({
    queryKey: ["label-counts", projectId, countBy, scope],
    queryFn: () => sequencesApi.getLabelCounts(projectId, countBy, scope),
    enabled: !!projectId && !!shape,
  });
  const tree = useMemo(
    () =>
      shape && labelCounts ? withCounts(shape.tree, labelCounts.counts) : (shape?.tree ?? []),
    [shape, labelCounts],
  );
  const hasTree = tree.length > 0;

  // Every live label ticked is the same as no filter, and keeps the URL
  // clean. Dead leaves (nothing under the page's filters) cannot be
  // ticked, so they do not count towards "everything". The modal never
  // applies an empty pick.
  const apply = (labels: string[]) => {
    const live = hasTree ? collectLiveLeafIds(tree) : null;
    const everything =
      live !== null && [...live].every((id) => labels.includes(id));
    onChange(everything ? undefined : labels);
  };

  if (filterOptions !== undefined && !hasTree) {
    return (
      <MultiSelect
        options={(filterOptions?.labels ?? []).map((lbl) => ({
          value: lbl,
          label: names[lbl] ?? lbl,
        }))}
        value={value ?? []}
        onChange={(v) => onChange(v.length ? v : undefined)}
        placeholder={t("verifyFilter.labels.all", "All labels")}
        searchPlaceholder={t("verifyFilter.labels.search", "Search labels...")}
        emptyMessage={t("verifyFilter.labels.none", "No labels found.")}
        summary={labelCount}
        capitalize
      />
    );
  }

  const picked = value ?? [];
  const text =
    picked.length === 0
      ? t("verifyFilter.labels.all", "All labels")
      : picked.length === 1
        ? (names[picked[0]] ?? labelCount(1))
        : labelCount(picked.length);

  return (
    <>
      <Button
        variant="outline"
        size="sm"
        className="min-h-9 w-full justify-start text-sm font-normal"
        disabled={!hasTree}
        onClick={() => setOpen(true)}
      >
        <span className="truncate">{text}</span>
      </Button>
      {hasTree && (
        <LabelFilterModal
          preBuiltTree={tree}
          allLeafIds={shape!.all_leaf_ids}
          selectedLabels={picked}
          onApply={apply}
          open={open}
          onOpenChange={setOpen}
          countUnit={countBy}
          countsLoading={!labelCounts}
        />
      )}
    </>
  );
}

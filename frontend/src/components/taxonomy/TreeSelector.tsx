/**
 * Shared tree selection component with virtualized rendering.
 *
 * Extracted from SpeciesSelector so the same tree logic serves both:
 * - Settings page (exclusion mode: selected = excluded labels)
 * - Verify filter modal (inclusion mode: selected = included labels)
 *
 * Uses @tanstack/react-virtual to render only visible rows, enabling
 * smooth scrolling even with 2,000+ nodes.
 *
 * Manages expand/collapse, search, bulk actions, and cascading toggle.
 * Does NOT manage data fetching, tree pruning, working-copy pattern,
 * dialog wrapping, or counter text — those are left to wrappers.
 */

import { t } from "i18next";
import { useState, useEffect, useMemo, useCallback, useRef } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { CheckCheck, X, ChevronDown, ChevronRight, Search } from "lucide-react";
import type { TaxonomyNode } from "../../api/types";
import { collectLiveLeafIds, isDeadLeaf } from "../../lib/taxonomy-utils";
import { Checkbox } from "../ui/checkbox";
import { Button } from "../ui/button";

const INDENT_PX = 32;
const ROW_INSET_PX = 12;

interface TreeSelectorProps {
  /** The tree to render (full or pruned). */
  tree: TaxonomyNode[];
  /** Currently selected/excluded leaf IDs. */
  selectedIds: Set<string>;
  /** "inclusion" = checked means selected; "exclusion" = checked means NOT in set (inverted). */
  mode: "inclusion" | "exclusion";
  /** Callback when selection changes. */
  onSelectionChange: (ids: Set<string>) => void;
  /** ScrollArea height (default "300px"). Ignored if fillHeight is set. */
  height?: string;
  /** If true, the component stretches to fill its parent instead of using a fixed height. */
  fillHeight?: boolean;
  /** Shown when tree is empty. */
  emptyMessage?: string;
  /** What is counted, an id: "file", "detection" or "sequence". Omit for settings tree (no item counts). */
  countUnit?: string;
  /** The counts are still on their way: the tree can be used already,
   *  and each leaf says "counting…" where its number goes. */
  countsLoading?: boolean;
}

/** A flattened row representing one visible node in the tree. */
interface FlatRow {
  node: TaxonomyNode;
  depth: number;
  isLastChild: boolean;
  /** Which ancestor levels need a vertical connector line. */
  ancestorLines: boolean[];
}

/** Recursively filter tree nodes by search query (case-insensitive match on name or annotation). */
function filterTree(nodes: TaxonomyNode[], query: string): TaxonomyNode[] {
  if (!query) return nodes;
  const lower = query.toLowerCase();
  const result: TaxonomyNode[] = [];
  for (const node of nodes) {
    const nameMatch = node.name.toLowerCase().includes(lower);
    const annotationMatch = node.annotation?.toLowerCase().includes(lower);
    if (nameMatch || annotationMatch) {
      result.push(node);
    } else if (node.children && node.children.length > 0) {
      const filteredChildren = filterTree(node.children, query);
      if (filteredChildren.length > 0) {
        result.push({ ...node, children: filteredChildren });
      }
    }
  }
  return result;
}

/** Collect all node IDs (parents + leaves) for expand/collapse. */
function collectAllNodeIds(nodes: TaxonomyNode[]): Set<string> {
  const ids = new Set<string>();
  const walk = (nodeList: TaxonomyNode[]) => {
    for (const node of nodeList) {
      ids.add(node.id);
      if (node.children) walk(node.children);
    }
  };
  walk(nodes);
  return ids;
}

/** Flatten tree into visible rows respecting expanded state. */
function flattenTree(
  nodes: TaxonomyNode[],
  expandedNodes: Set<string>,
  depth: number = 0,
  ancestorLines: boolean[] = [],
): FlatRow[] {
  const rows: FlatRow[] = [];
  for (let i = 0; i < nodes.length; i++) {
    const node = nodes[i];
    const isLast = i === nodes.length - 1;
    rows.push({ node, depth, isLastChild: isLast, ancestorLines: [...ancestorLines] });

    const hasChildren = node.children && node.children.length > 0;
    if (hasChildren && expandedNodes.has(node.id)) {
      const childAncestorLines = depth > 0
        ? [...ancestorLines, !isLast]
        : [];
      rows.push(...flattenTree(node.children, expandedNodes, depth + 1, childAncestorLines));
    }
  }
  return rows;
}

/** Sum node.count for all leaves in the tree that are in the given ID set. */
function sumLeafCounts(nodes: TaxonomyNode[], ids: Set<string>): number {
  let total = 0;
  for (const node of nodes) {
    if (!node.children || node.children.length === 0) {
      if (ids.has(node.id) && node.count != null) {
        total += node.count;
      }
    } else {
      total += sumLeafCounts(node.children, ids);
    }
  }
  return total;
}

/** Sum node.count for all leaves in the tree. */
function sumAllLeafCounts(nodes: TaxonomyNode[]): number {
  let total = 0;
  for (const node of nodes) {
    if (!node.children || node.children.length === 0) {
      if (node.count != null) total += node.count;
    } else {
      total += sumAllLeafCounts(node.children);
    }
  }
  return total;
}

/** "12 files", for the unit the caller counts in. */
function countText(unit: string, count: number): string {
  switch (unit) {
    case "file":
      return t("taxonomy.count.files", { count, defaultValue_one: "{{count}} file", defaultValue_other: "{{count}} files" });
    case "detection":
      return t("taxonomy.count.detections", { count, defaultValue_one: "{{count}} detection", defaultValue_other: "{{count}} detections" });
    default:
      return t("taxonomy.count.sequences", { count, defaultValue_one: "{{count}} sequence", defaultValue_other: "{{count}} sequences" });
  }
}

/** "3 of 12 files": the part of the total that is ticked. */
function countOfText(unit: string, selected: number, count: number): string {
  switch (unit) {
    case "file":
      return t("taxonomy.countOf.files", { selected, count, defaultValue_one: "{{selected}} of {{count}} file", defaultValue_other: "{{selected}} of {{count}} files" });
    case "detection":
      return t("taxonomy.countOf.detections", { selected, count, defaultValue_one: "{{selected}} of {{count}} detection", defaultValue_other: "{{selected}} of {{count}} detections" });
    default:
      return t("taxonomy.countOf.sequences", { selected, count, defaultValue_one: "{{selected}} of {{count}} sequence", defaultValue_other: "{{selected}} of {{count}} sequences" });
  }
}

/** Compute checkbox state for a node (recursive for parents).

 * A dead leaf (see `isDeadLeaf`) cannot be ticked, and a parent whose
 * every descendant is dead is dead too. Dead leaves do not count
 * towards a parent's all/any-checked state, so a genus whose live
 * species are all ticked reads as ticked. */
function getCheckState(
  node: TaxonomyNode,
  selectedIds: Set<string>,
  excludedMode: boolean,
): { checked: boolean; indeterminate: boolean; dead: boolean } {
  const isLeaf = !node.children || node.children.length === 0;
  if (isLeaf) {
    const isInSet = selectedIds.has(node.id);
    return {
      checked: excludedMode ? !isInSet : isInSet,
      indeterminate: false,
      dead: isDeadLeaf(node),
    };
  }

  let allChecked = true;
  let anyChecked = false;
  let anyLive = false;

  for (const child of node.children) {
    const state = getCheckState(child, selectedIds, excludedMode);
    if (state.dead) continue;
    anyLive = true;
    if (state.checked && !state.indeterminate) {
      anyChecked = true;
    } else {
      allChecked = false;
    }
    if (state.indeterminate || state.checked) {
      anyChecked = true;
    }
  }

  if (!anyLive) return { checked: false, indeterminate: false, dead: true };
  if (allChecked) return { checked: true, indeterminate: false, dead: false };
  if (anyChecked) return { checked: false, indeterminate: true, dead: false };
  return { checked: false, indeterminate: false, dead: false };
}

const ROW_HEIGHT = 32;

export function TreeSelector({
  tree,
  selectedIds,
  mode,
  onSelectionChange,
  height = "300px",
  fillHeight = false,
  emptyMessage = t("taxonomy.tree.empty", "No labels available"),
  countUnit,
  countsLoading = false,
}: TreeSelectorProps) {
  const [expandedNodes, setExpandedNodes] = useState<Set<string>>(new Set());
  const [searchQuery, setSearchQuery] = useState("");
  const scrollRef = useRef<HTMLDivElement>(null);

  // Expand all nodes when a tree with other nodes loads. Keyed on the
  // node ids, not the tree object: counts arriving for the same tree must
  // not undo what the user folded.
  const nodeIdsKey = useMemo(() => [...collectAllNodeIds(tree)].join("|"), [tree]);
  useEffect(() => {
    setExpandedNodes(collectAllNodeIds(tree));
  }, [nodeIdsKey]); // eslint-disable-line react-hooks/exhaustive-deps -- `tree` changes with every count update; the ids are what matter

  // Filtered tree from search
  const filteredTree = useMemo(
    () => filterTree(tree, searchQuery),
    [tree, searchQuery]
  );

  // Flatten tree into visible rows
  const flatRows = useMemo(
    () => flattenTree(filteredTree, expandedNodes),
    [filteredTree, expandedNodes]
  );

  // Virtualizer
  const virtualizer = useVirtualizer({
    count: flatRows.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => ROW_HEIGHT,
    overscan: 20,
  });

  // All leaf IDs in the full tree (for bulk actions)
  // The leaves that can be ticked; dead ones are never added by a bulk
  // action or a parent tick, and never counted as a category.
  const allLeafIds = useMemo(() => collectLiveLeafIds(tree), [tree]);

  // Toggle a node and all its descendant leaves
  const toggleNodeAndDescendants = useCallback(
    (node: TaxonomyNode, add: boolean, set: Set<string>) => {
      if (!node.children || node.children.length === 0) {
        if (add) {
          if (!isDeadLeaf(node)) set.add(node.id);
        } else {
          set.delete(node.id);
        }
      } else {
        for (const child of node.children) {
          toggleNodeAndDescendants(child, add, set);
        }
      }
    },
    []
  );

  const handleToggle = useCallback(
    (nodeId: string, checked: boolean) => {
      const newSet = new Set(selectedIds);

      const findAndToggle = (nodes: TaxonomyNode[]): boolean => {
        for (const node of nodes) {
          if (node.id === nodeId) {
            if (mode === "exclusion") {
              toggleNodeAndDescendants(node, !checked, newSet);
            } else {
              toggleNodeAndDescendants(node, checked, newSet);
            }
            return true;
          }
          if (node.children && findAndToggle(node.children)) return true;
        }
        return false;
      };

      findAndToggle(tree);
      onSelectionChange(newSet);
    },
    [tree, selectedIds, mode, onSelectionChange, toggleNodeAndDescendants]
  );

  const handleExpand = useCallback((nodeId: string, expanded: boolean) => {
    setExpandedNodes((prev) => {
      const next = new Set(prev);
      if (expanded) next.add(nodeId);
      else next.delete(nodeId);
      return next;
    });
  }, []);

  // Bulk actions
  const handleSelectAll = useCallback(() => {
    if (mode === "exclusion") {
      onSelectionChange(new Set());
    } else {
      onSelectionChange(new Set(allLeafIds));
    }
  }, [mode, allLeafIds, onSelectionChange]);

  const handleClearAll = useCallback(() => {
    if (mode === "exclusion") {
      onSelectionChange(new Set(allLeafIds));
    } else {
      onSelectionChange(new Set());
    }
  }, [mode, allLeafIds, onSelectionChange]);

  const handleExpandAll = useCallback(() => {
    setExpandedNodes(collectAllNodeIds(tree));
  }, [tree]);

  const handleCollapseAll = useCallback(() => {
    setExpandedNodes(new Set());
  }, []);

  // Compute counter text
  const counterText = useMemo(() => {
    const totalCategories = allLeafIds.size;
    if (mode === "exclusion") {
      // Count only exclusions this tree knows. A model switch can leave the
      // previous model's names in the list until the form prunes them, and
      // subtracting those read "-1839 of 18". Same rule as
      // LabelSelectionField's "X of Y included" caption.
      const excludedHere = [...selectedIds].filter((id) => allLeafIds.has(id)).length;
      const includedCount = totalCategories - excludedHere;
      return excludedHere > 0
        ? t("taxonomy.tree.includedExcluded", "Currently included {{included}} of {{total}} ({{excluded}} excluded)", {
            included: includedCount,
            total: totalCategories,
            excluded: excludedHere,
          })
        : t("taxonomy.tree.included", "Currently included {{included}} of {{total}}", {
            included: includedCount,
            total: totalCategories,
          });
    }
    // Only leaves that can be ticked count: a selection carried over from
    // another filter may hold a dead leaf, which is not a chosen category.
    const selectedCount = [...selectedIds].filter((id) => allLeafIds.has(id)).length;
    const text = t("taxonomy.tree.selected", {
      selected: selectedCount,
      count: totalCategories,
      defaultValue_one: "{{selected}} of {{count}} category selected",
      defaultValue_other: "{{selected}} of {{count}} categories selected",
    });
    if (countUnit && !countsLoading) {
      const selectedItemCount = sumLeafCounts(tree, selectedIds);
      const totalItemCount = sumAllLeafCounts(tree);
      return `${text} (${countOfText(countUnit, selectedItemCount, totalItemCount)})`;
    }
    return text;
  }, [allLeafIds, selectedIds, mode, countUnit, countsLoading, tree]);

  const selectLabel = mode === "exclusion" ? t("taxonomy.tree.includeAll", "Include all") : t("common.selectAll", "Select all");
  const clearLabel = mode === "exclusion" ? t("taxonomy.tree.excludeAll", "Exclude all") : t("common.clearAll", "Clear all");
  const excludedMode = mode === "exclusion";

  return (
    <div className={`space-y-2 border rounded-md p-3${fillHeight ? " h-full flex flex-col overflow-hidden" : ""}`}>
      <p className="text-sm text-muted-foreground">{counterText}</p>
      <div className="relative">
        <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 h-4 w-4 text-muted-foreground" />
        <input
          type="text"
          placeholder={t("taxonomy.tree.search", "Search labels...")}
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          className="flex h-9 w-full rounded-md border border-input bg-background pl-9 pr-3 py-1 text-sm shadow-sm transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
        />
      </div>

      {/* Bulk action buttons */}
      <div className="flex items-center justify-between gap-2 flex-wrap">
        <Button
          type="button"
          variant="outline"
          size="sm"
          onClick={handleSelectAll}
          className="flex-1 min-w-[100px]"
        >
          <CheckCheck className="h-4 w-4 mr-1.5" />
          {selectLabel}
        </Button>
        <Button
          type="button"
          variant="outline"
          size="sm"
          onClick={handleClearAll}
          className="flex-1 min-w-[100px]"
        >
          <X className="h-4 w-4 mr-1.5" />
          {clearLabel}
        </Button>
        <Button
          type="button"
          variant="outline"
          size="sm"
          onClick={handleExpandAll}
          className="flex-1 min-w-[100px]"
        >
          <ChevronDown className="h-4 w-4 mr-1.5" />
          {t("taxonomy.tree.expandAll", "Expand all")}
        </Button>
        <Button
          type="button"
          variant="outline"
          size="sm"
          onClick={handleCollapseAll}
          className="flex-1 min-w-[100px]"
        >
          <ChevronRight className="h-4 w-4 mr-1.5" />
          {t("taxonomy.tree.collapseAll", "Collapse all")}
        </Button>
      </div>

      {/* Virtualized tree */}
      {flatRows.length > 0 ? (
        <div
          ref={scrollRef}
          className={`scroll-shade border rounded-md bg-background overflow-auto${fillHeight ? " h-0 flex-grow" : ""}`}
          style={fillHeight ? undefined : { height }}
        >
          <div
            style={{
              height: `${virtualizer.getTotalSize()}px`,
              width: "100%",
              position: "relative",
            }}
          >
            {virtualizer.getVirtualItems().map((virtualRow) => {
              const { node, depth, isLastChild, ancestorLines } = flatRows[virtualRow.index];
              const hasChildren = node.children && node.children.length > 0;
              const isLeaf = !hasChildren;
              const expanded = expandedNodes.has(node.id);
              const { checked, indeterminate, dead } = getCheckState(
                node, selectedIds, excludedMode,
              );
              const indent = depth * INDENT_PX;

              return (
                <div
                  key={node.id}
                  style={{
                    position: "absolute",
                    top: 0,
                    left: 0,
                    width: "100%",
                    height: `${ROW_HEIGHT}px`,
                    transform: `translateY(${virtualRow.start}px)`,
                  }}
                >
                  <div
                    className={`flex items-center h-full px-3 rounded relative ${
                      dead ? "cursor-default" : "hover:bg-accent cursor-pointer"
                    }`}
                    style={{ paddingLeft: `${indent + ROW_INSET_PX}px` }}
                    onClick={() => {
                      if (!dead) handleToggle(node.id, !checked);
                    }}
                  >
                    {/* Tree connector lines */}
                    {depth > 0 && (
                      <>
                        {ancestorLines.map((needsLine, idx) =>
                          needsLine ? (
                            <div
                              key={`a-${idx}`}
                              className="absolute border-l border-input"
                              style={{
                                left: `${idx * INDENT_PX + INDENT_PX / 2 + ROW_INSET_PX}px`,
                                top: 0,
                                bottom: 0,
                              }}
                            />
                          ) : null
                        )}
                        <div
                          className="absolute border-l border-input"
                          style={{
                            left: `${(depth - 1) * INDENT_PX + INDENT_PX / 2 + ROW_INSET_PX}px`,
                            top: 0,
                            bottom: isLastChild ? "50%" : 0,
                          }}
                        />
                        <div
                          className="absolute border-b border-input"
                          style={{
                            left: `${(depth - 1) * INDENT_PX + INDENT_PX / 2 + ROW_INSET_PX}px`,
                            top: "50%",
                            width: `${INDENT_PX / 2}px`,
                          }}
                        />
                      </>
                    )}

                    {/* Expand/collapse icon */}
                    {hasChildren ? (
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          handleExpand(node.id, !expanded);
                        }}
                        className="mr-1 w-4 h-4 flex items-center justify-center text-xs relative z-10"
                      >
                        {expanded ? "▼" : "▶"}
                      </button>
                    ) : (
                      <span className="mr-1 w-4 h-4" />
                    )}

                    {/* Checkbox */}
                    <Checkbox
                      checked={checked}
                      indeterminate={indeterminate}
                      disabled={dead}
                      onCheckedChange={(newChecked) => handleToggle(node.id, !!newChecked)}
                    />

                    {/* Node label. A dead node (nothing under the page's
                        filters) stays in the tree, muted and not
                        tickable; its count says why. */}
                    <span
                      className={`ml-2 text-sm truncate${
                        dead ? " text-muted-foreground" : ""
                      }`}
                    >
                      {node.name}
                      {node.annotation && (
                        <>
                          {" "}
                          (<em>{node.annotation}</em>)
                        </>
                      )}
                      {isLeaf && countUnit && countsLoading && (
                        <span className="ml-1 text-muted-foreground text-xs">
                          ({t("taxonomy.tree.counting", "counting…")})
                        </span>
                      )}
                      {isLeaf && node.count != null && countUnit && !countsLoading && (
                        <span className="ml-1 text-muted-foreground text-xs">
                          ({countText(countUnit, node.count)})
                        </span>
                      )}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      ) : (
        <div className="text-sm text-muted-foreground py-4">
          {searchQuery ? t("taxonomy.tree.noMatch", "No matching labels") : emptyMessage}
        </div>
      )}
    </div>
  );
}

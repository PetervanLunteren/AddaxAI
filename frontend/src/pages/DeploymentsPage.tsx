/**
 * Deployments metadata management page.
 *
 * Table-based view of all deployments in a project with sorting, filters, and edit actions.
 */

import { t } from "i18next";
import { useState, useMemo, useEffect } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useParams, useSearchParams, useNavigate } from "react-router-dom";
import { Search, MoreVertical, Pencil, Trash2, ArrowUp, ArrowDown, Tent, AlertTriangle, Plus, Info, Scissors, Ruler, Crosshair } from "lucide-react";
import { toast } from "sonner";
import { deploymentsApi } from "../api/deployments";
import { distanceApi, modelSetupRequired } from "../api/distance";
import { sitesApi } from "../api/sites";
import { basename } from "../lib/path-utils";
import type {
  DeploymentResponse,
  DeploymentStatsOnly,
  DistanceStatus,
  SetupModel,
} from "../api/types";
import { Badge } from "../components/ui/badge";
import { Button } from "../components/ui/button";
import { Card, CardContent } from "../components/ui/card";
import { Checkbox } from "../components/ui/checkbox";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "../components/ui/table";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "../components/ui/dropdown-menu";
import { FilterBar, type FilterFieldDef, type FilterValues } from "../components/ui/filter-bar";
import { SelectAllCheckbox } from "../components/ui/select-all-checkbox";
import { TableSelectionBar } from "../components/ui/table-selection-bar";
import { TagPills } from "../components/ui/tag-pills";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "../components/ui/tooltip";
import { WhyOff } from "../components/ui/why-off";
import { filtersFromSearchParams, filtersToSearchParams, NO_SITE_SENTINEL, type FilterSchema } from "../lib/filter-url";
import { formatShortDate } from "../lib/datetime";
import { formatLocale } from "../lib/locale";
import { cn } from "../lib/utils";
import { DeploymentInfoSheet } from "../components/deployments/DeploymentInfoSheet";
import { DistanceReferenceDialog } from "../components/deployments/DistanceReferenceDialog";
import { EditDeploymentDialog } from "../components/deployments/EditDeploymentDialog";
import {
  DeleteDeploymentDialog,
  type DeleteDeploymentTarget,
} from "../components/deployments/DeleteDeploymentDialog";
import {
  SplitDeploymentDialog,
  type SplitDeploymentTarget,
} from "../components/deployments/SplitDeploymentDialog";
import { RelinkGroupBanner } from "../components/deployments/RelinkGroupBanner";
import { ModelSetupDialog } from "../components/models/ModelSetupDialog";
import { useDistanceRun } from "../lib/distance-run";
import { nextForReference } from "../lib/distance-reference";
import { distanceStatusLabel, needsDistanceRun, runnableIds } from "../lib/distance-status";
import { isBrokenDeployment } from "../hooks/useBrokenDeployments";
import { useBulkSelection } from "../hooks/useBulkSelection";

type SortField =
  | "folder"
  | "site_name"
  | "period"
  | "file_count"
  | "notes"
  | "tag_count";
type SortDir = "asc" | "desc";

/**
 * Leaf segment of a folder path. Used as a deployment's primary
 * identifier in the table ("deployment_001" out of
 * `/data/project/site/deployment_001`, also `C:\...\deployment_001`).
 * Falls back to a single dash when folder_path is null (legacy /
 * unlinked deployments).
 */
function folderBasename(path: string | null): string {
  return basename(path) || "-";
}

/**
 * Render a deployment's period as a single readable string.
 *
 * Null end date (no files loaded yet) → just the start date. Same-day
 * deployments collapse to one date plus "(1 day)". Multi-day
 * deployments show start-end with an inclusive day count.
 */
function formatPeriod(start: string, end: string | null): string {
  const s = formatShortDate(start);
  if (!end) return s;
  if (start === end) return t("deployments.period.sameDay", "{{date}} (1 day)", { date: s });
  const days =
    Math.round(
      (new Date(end).getTime() - new Date(start).getTime()) / 86_400_000,
    ) + 1;
  return t("deployments.period.days", {
    count: days,
    from: s,
    to: formatShortDate(end),
    defaultValue_one: "{{from}} - {{to}} ({{count}} day)",
    defaultValue_other: "{{from}} - {{to}} ({{count}} days)",
  });
}

const FILTER_SCHEMA: FilterSchema = {
  search: "string",
  site_ids: "string[]",
  date_from: "date",
  date_to: "date",
  tag_keys: "string[]",
};

interface DeploymentRow extends DeploymentResponse {
  /** Rendered site name, `-` when the deployment has no site. */
  site_name: string;
  /** Leaf of folder_path, used as the primary table identifier. */
  folder_basename: string;
  file_count: number;
  sequence_count: number;
  detection_count: number;
  distance: DistanceStatus;
}

function SortIcon({ field, sortField, sortDir }: { field: SortField; sortField: SortField; sortDir: SortDir }) {
  if (field !== sortField) return null;
  return sortDir === "asc"
    ? <ArrowUp className="ml-1 inline h-3.5 w-3.5" />
    : <ArrowDown className="ml-1 inline h-3.5 w-3.5" />;
}


export function DeploymentsPage() {
  const { projectId } = useParams<{ projectId: string }>();
  const navigate = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();
  const filters = useMemo(
    () => filtersFromSearchParams(searchParams, FILTER_SCHEMA),
    [searchParams]
  );
  const search = (filters.search as string | undefined) ?? "";
  const siteIds = useMemo(
    () => (filters.site_ids as string[] | undefined) ?? [],
    [filters]
  );
  const dateFrom = (filters.date_from as string | undefined) ?? "";
  const dateTo = (filters.date_to as string | undefined) ?? "";
  const tagKeysFilter = useMemo(
    () => (filters.tag_keys as string[] | undefined) ?? [],
    [filters]
  );

  const [sortField, setSortField] = useState<SortField>("period");
  const [sortDir, setSortDir] = useState<SortDir>("desc");
  const [editingDeployment, setEditingDeployment] = useState<DeploymentResponse | null>(null);
  const [deletingDeployments, setDeletingDeployments] = useState<DeleteDeploymentTarget[]>([]);
  const [splittingDeployment, setSplittingDeployment] = useState<SplitDeploymentTarget | null>(null);
  const [infoDeploymentId, setInfoDeploymentId] = useState<string | null>(null);
  // The deployment whose reference points of distance estimation are open.
  const [distanceDialogId, setDistanceDialogId] = useState<string | null>(null);
  const queryClient = useQueryClient();

  // The rows ticked for an action on many deployments at once.

  // Distance runs: one deployment (its row menu or its sheet) or the
  // selection (the bar above the table), through one function. A missing
  // depth model opens its setup, and the run starts when it is ready.
  // Answers whether the run started.
  const openDistanceRun = useDistanceRun((state) => state.open);
  const [setupModel, setSetupModel] = useState<{ model: SetupModel; deploymentIds: string[] } | null>(null);
  const startEstimate = async (deploymentIds: string[]): Promise<boolean> => {
    try {
      const { job_id } = await distanceApi.estimate(projectId!, deploymentIds);
      openDistanceRun(job_id);
      return true;
    } catch (err) {
      const model = modelSetupRequired(err);
      if (model) setSetupModel({ model, deploymentIds });
      else toast.error(t("deployments.estimate.failed", "Could not start the distance estimation"), {
        description: err instanceof Error ? err.message : String(err),
      });
      return false;
    }
  };

  // Deep link support: `?info=<id>` auto-opens the info sheet for a
  // specific deployment (used by the queue's "already a deployment"
  // banner). Strip the param after reading so back/refresh doesn't
  // repeatedly re-open the sheet.
  useEffect(() => {
    const id = searchParams.get("info");
    if (id) {
      setInfoDeploymentId(id);
      const next = new URLSearchParams(searchParams);
      next.delete("info");
      setSearchParams(next, { replace: true });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleFilterChange = (next: FilterValues) => {
    setSearchParams(filtersToSearchParams(next, FILTER_SCHEMA));
  };

  const { data: deployments, isLoading: deploymentsLoading } = useQuery({
    queryKey: ["deployments", projectId],
    queryFn: () => deploymentsApi.list({ projectId: projectId! }),
    enabled: !!projectId,
  });

  const { data: bulkStats } = useQuery({
    queryKey: ["deployment-stats", projectId],
    queryFn: () => deploymentsApi.getBulkStats(projectId!),
    enabled: !!projectId,
    // Fetched on every visit: the distance status in it changes with any
    // box that is moved, drawn or verified on another page, and a fresh
    // "Estimated" kept the run switched off for a deployment with work.
    staleTime: 0,
  });

  const { data: sites } = useQuery({
    queryKey: ["sites", projectId],
    queryFn: () => sitesApi.list(projectId),
    enabled: !!projectId,
  });

  const siteMap = useMemo(() => {
    const map = new Map<string, string>();
    if (sites) {
      for (const s of sites) {
        map.set(s.id, s.name);
      }
    }
    return map;
  }, [sites]);

  const toggleSort = (field: SortField) => {
    if (sortField === field) {
      setSortDir(sortDir === "asc" ? "desc" : "asc");
    } else {
      setSortField(field);
      setSortDir("asc");
    }
  };

  // Merge deployments with site names and stats. Renders a dash when
  // the deployment has no site assigned.
  const rows: DeploymentRow[] = useMemo(() => {
    if (!deployments) return [];
    return deployments.map((d) => {
      const stats: DeploymentStatsOnly = bulkStats?.[d.id] ?? {
        file_count: 0,
        sequence_count: 0,
        detection_count: 0,
        distance: { status: "none", missing_files: 0, other_shape_files: 0 },
      };
      const siteName = d.site_id ? (siteMap.get(d.site_id) ?? t("deployments.site.unknown", "Unknown")) : t("common.noSite", "(no site)");
      return {
        ...d,
        site_name: siteName,
        folder_basename: folderBasename(d.folder_path),
        file_count: stats.file_count,
        sequence_count: stats.sequence_count,
        detection_count: stats.detection_count,
        distance: stats.distance,
      };
    });
  }, [deployments, bulkStats, siteMap]);

  // Filter and sort
  const filtered = useMemo(() => {
    let result = [...rows];

    // Site filter (multi-select). The reserved NO_SITE_SENTINEL token
    // matches deployments with site_id IS NULL.
    if (siteIds.length > 0) {
      const wantsNoSite = siteIds.includes(NO_SITE_SENTINEL);
      const realIds = new Set(siteIds.filter((id) => id !== NO_SITE_SENTINEL));
      result = result.filter((d) => {
        if (wantsNoSite && d.site_id == null) return true;
        if (d.site_id != null && realIds.has(d.site_id)) return true;
        return false;
      });
    }

    // Date range filter
    if (dateFrom) {
      result = result.filter((d) => d.start_date_local >= dateFrom);
    }
    if (dateTo) {
      result = result.filter((d) => d.start_date_local <= dateTo);
    }

    // Text search
    if (search) {
      const q = search.toLowerCase();
      result = result.filter((d) => {
        if (d.folder_basename.toLowerCase().includes(q)) return true;
        if (d.site_name.toLowerCase().includes(q)) return true;
        if (d.id.toLowerCase().includes(q)) return true;
        if (d.notes && d.notes.toLowerCase().includes(q)) return true;
        for (const [k, v] of Object.entries(d.tags ?? {})) {
          if (k.toLowerCase().includes(q) || v.toLowerCase().includes(q)) {
            return true;
          }
        }
        return false;
      });
    }

    // Tag keys multi-select (deployment has at least one of the selected keys)
    if (tagKeysFilter.length > 0) {
      const set = new Set(tagKeysFilter);
      result = result.filter((d) => {
        for (const k of Object.keys(d.tags ?? {})) {
          if (set.has(k)) return true;
        }
        return false;
      });
    }

    // Sort. `period` sorts by start date (ISO strings lex-sort chronologically).
    const getSortValue = (
      d: DeploymentRow,
      field: SortField,
    ): string | number | null => {
      if (field === "tag_count") return Object.keys(d.tags ?? {}).length;
      if (field === "period") return d.start_date_local;
      if (field === "folder") return d.folder_basename;
      return d[field];
    };

    result.sort((a, b) => {
      let aVal = getSortValue(a, sortField);
      let bVal = getSortValue(b, sortField);

      if (aVal == null && bVal == null) return 0;
      if (aVal == null) return 1;
      if (bVal == null) return -1;

      if (typeof aVal === "string") aVal = aVal.toLowerCase();
      if (typeof bVal === "string") bVal = (bVal as string).toLowerCase();

      if (aVal < bVal) return sortDir === "asc" ? -1 : 1;
      if (aVal > bVal) return sortDir === "asc" ? 1 : -1;
      return 0;
    });

    return result;
  }, [rows, siteIds, dateFrom, dateTo, search, tagKeysFilter, sortField, sortDir]);

  // A selection holds visible rows only (`useBulkSelection`), so the count
  // and the run are over what the table shows.
  const visibleIds = useMemo(() => filtered.map((r) => r.id), [filtered]);
  const selection = useBulkSelection<string>(visibleIds);
  const selectedCount = selection.selected.size;
  const toEstimate = runnableIds(filtered, selection.selected);

  // Re-stat every folder when this page opens, then refresh the list.
  //
  // This is the page that fixes a missing folder, so it has to read the
  // disk rather than trust a status recorded earlier. Nothing else
  // re-checks a deployment already marked needs_relink, so a drive
  // plugged back in outside the app kept being reported as missing; and
  // the failed-image detection can only notice deployments whose images
  // actually tried to load, so a browser-cached thumbnail hid a broken
  // folder from the count.
  //
  // Runs once per mount. `useEffect` rather than a query because it
  // mutates server state and the result is read through the deployments
  // list, not through this call.
  useEffect(() => {
    if (!projectId) return;
    let cancelled = false;
    void deploymentsApi
      .checkAllFolders(projectId)
      .then(() => {
        if (cancelled) return;
        queryClient.invalidateQueries({ queryKey: ["deployments", projectId] });
      })
      .catch(() => {
        /* the list still renders from the statuses already stored */
      });
    return () => {
      cancelled = true;
    };
  }, [projectId, queryClient]);

  // Broken deployments grouped by their deepest missing ancestor.
  // Grouping happens on the backend because only the filesystem knows
  // which ancestor was actually renamed — see /api/deployments/group-broken.
  const brokenItems = useMemo(
    () =>
      (deployments ?? [])
        .filter((d) => isBrokenDeployment(d) && d.folder_path)
        .map((d) => ({ id: d.id, folder_path: d.folder_path! })),
    [deployments]
  );

  const brokenGroupsQuery = useQuery({
    queryKey: ["broken-groups", projectId, brokenItems],
    queryFn: () => deploymentsApi.groupBroken({ items: brokenItems }),
    enabled: brokenItems.length > 0,
    staleTime: 30_000,
  });

  const brokenGroups = brokenGroupsQuery.data?.groups ?? [];

  const deploymentsById = useMemo(() => {
    const map = new Map<string, DeploymentResponse>();
    for (const d of deployments ?? []) map.set(d.id, d);
    return map;
  }, [deployments]);

  // Every hook has to be called above this line. React matches hooks
  // across renders by call order alone, so a render that returns early
  // and skips some makes the next one fail with "Rendered fewer hooks
  // than expected". This particular guard cannot fire (the router never
  // matches an empty :projectId, so the page only mounts with one), but
  // adding an `if (isLoading) return <Skeleton />` here would, and that
  // is an ordinary-looking line to add.
  if (!projectId) {
    return <div>{t("common.projectIdMissing", "Project ID missing")}</div>;
  }

  const isLoading = deploymentsLoading;
  const headClass = cn("cursor-pointer select-none hover:text-foreground");

  // Distinct tag keys across all loaded deployments, sorted alphabetically.
  const tagKeyOptions = (() => {
    const set = new Set<string>();
    for (const d of deployments ?? []) {
      for (const k of Object.keys(d.tags ?? {})) {
        if (k.trim()) set.add(k);
      }
    }
    return Array.from(set)
      .sort((a, b) => a.localeCompare(b, formatLocale()))
      .map((k) => ({ value: k, label: k }));
  })();

  const filterFields: FilterFieldDef[] = [
    { kind: "search", key: "search", label: t("common.search", "Search"), placeholder: t("sites.filter.searchPlaceholder", "Search names, IDs, etc...") },
    {
      kind: "multi-select",
      key: "site_ids",
      label: t("common.sites", "Sites"),
      options: [
        { value: NO_SITE_SENTINEL, label: t("common.noSite", "(no site)") },
        ...(sites ?? []).map((s) => ({ value: s.id, label: s.name })),
      ],
      placeholder: t("sites.field.all", "All sites"),
      summary: (n) => t("common.siteCount", {
        count: n,
        defaultValue_one: "{{count}} site",
        defaultValue_other: "{{count}} sites",
      }),
    },
    {
      kind: "date_range",
      key: "date_from",
      toKey: "date_to",
      label: t("common.dateRange", "Date range"),
    },
    {
      kind: "multi-select",
      key: "tag_keys",
      label: t("sites.filter.tagKeys", "Tag keys"),
      options: tagKeyOptions,
      placeholder: t("sites.filter.allTagKeys", "All tag keys"),
      summary: (n) => t("sites.filter.tagCount", {
        count: n,
        defaultValue_one: "{{count}} tag",
        defaultValue_other: "{{count}} tags",
      }),
    },
  ];

  return (
    <div className="min-h-screen">
      {/* Header */}
      <header className="border-b bg-card/80 backdrop-blur-sm">
        <div className="mx-auto max-w-7xl px-4 py-4 sm:px-6 lg:px-8">
          <div className="flex items-center justify-between">
            <div>
              <h1 className="text-2xl font-bold tracking-tight">{t("common.deployments", "Deployments")}</h1>
              <p className="text-sm text-muted-foreground">
                {t("deployments.page.subtitle", "Camera deployment periods across all sites")}
              </p>
            </div>
            <div className="flex items-center gap-2">
              <Button onClick={() => navigate(`/projects/${projectId}/process`)}>
                <Plus className="mr-2 h-4 w-4" />
                {t("deployments.page.new", "New deployment")}
              </Button>
            </div>
          </div>
        </div>
      </header>

      {/* Main content */}
      <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
        {/* Filter bar */}
        <div className="mb-6">
          <FilterBar
            value={filters}
            onChange={handleFilterChange}
            fields={filterFields}
          />
        </div>

        {/* One recovery banner per group of missing folders. */}
        {brokenGroups.length > 0 && (
          <div className="mb-6">
            {brokenGroups.map((g) => (
              <RelinkGroupBanner
                key={g.prefix}
                group={g}
                projectId={projectId}
                siteNames={Object.fromEntries(siteMap.entries())}
                deploymentsById={deploymentsById}
              />
            ))}
          </div>
        )}

        {/* The actions on the selected rows. An action runs on the rows it
            applies to and skips the rest, and its count says how many. */}
        {selectedCount > 0 && (
          <TableSelectionBar
            label={t("deployments.selected", {
              count: filtered.length,
              selected: selectedCount,
              defaultValue_one: "{{selected}} of {{count}} deployment selected",
              defaultValue_other: "{{selected}} of {{count}} deployments selected",
            })}
            onClear={selection.clear}
          >
            <TooltipProvider delayDuration={100}>
              <WhyOff
                reason={
                  toEstimate.length > 0
                    ? null
                    : t("deployments.estimate.nothing", "None of the selected deployments has distances to estimate")
                }
              >
                <Button
                  variant="outline"
                  size="sm"
                  disabled={toEstimate.length === 0}
                  onClick={async () => {
                    if (await startEstimate(toEstimate)) selection.clear();
                  }}
                >
                  <Ruler className="mr-2 h-4 w-4" />
                  {t("deployments.estimate.selected", "Estimate distances ({{number}})", {
                    number: toEstimate.length,
                  })}
                </Button>
              </WhyOff>
            </TooltipProvider>
            <Button
              variant="outline"
              size="sm"
              className="text-destructive"
              onClick={() =>
                setDeletingDeployments(
                  filtered
                    .filter((r) => selection.selected.has(r.id))
                    .map((r) => ({
                      id: r.id,
                      folder_basename: r.folder_basename,
                      site_name: r.site_name,
                      start_date_local: r.start_date_local,
                    })),
                )
              }
            >
              <Trash2 className="mr-2 h-4 w-4" />
              {t("deployments.delete.selected", "Delete ({{number}})", { number: selectedCount })}
            </Button>
          </TableSelectionBar>
        )}

        {isLoading ? (
          <div className="text-center py-12 text-muted-foreground">{t("deployments.page.loading", "Loading deployments...")}</div>
        ) : filtered.length > 0 ? (
          <div className="rounded-lg border bg-card">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="w-10">
                    <div className="flex items-center justify-center">
                      <SelectAllCheckbox
                        visibleIds={filtered.map((d) => d.id)}
                        selected={selection.selected}
                        onToggle={selection.setMany}
                        ariaLabel={t("deployments.page.selectAll", "Select all deployments")}
                      />
                    </div>
                  </TableHead>
                  <TableHead className={headClass} onClick={() => toggleSort("folder")}>
                    {t("deployments.column.folder", "Folder")}<SortIcon field="folder" sortField={sortField} sortDir={sortDir} />
                  </TableHead>
                  <TableHead className={headClass} onClick={() => toggleSort("site_name")}>
                    {t("deployments.column.site", "Site")}<SortIcon field="site_name" sortField={sortField} sortDir={sortDir} />
                  </TableHead>
                  <TableHead className={headClass} onClick={() => toggleSort("period")}>
                    {t("deployments.column.period", "Period")}<SortIcon field="period" sortField={sortField} sortDir={sortDir} />
                  </TableHead>
                  <TableHead className={headClass} onClick={() => toggleSort("file_count")}>
                    {t("common.files", "Files")}<SortIcon field="file_count" sortField={sortField} sortDir={sortDir} />
                  </TableHead>
                  <TableHead>{t("deployments.column.distance", "Distance")}</TableHead>
                  <TableHead className={headClass} onClick={() => toggleSort("notes")}>
                    {t("common.notes", "Notes")}<SortIcon field="notes" sortField={sortField} sortDir={sortDir} />
                  </TableHead>
                  <TableHead className={headClass} onClick={() => toggleSort("tag_count")}>
                    {t("common.tags", "Tags")}<SortIcon field="tag_count" sortField={sortField} sortDir={sortDir} />
                  </TableHead>
                  <TableHead className="w-10" />
                </TableRow>
              </TableHeader>
              <TableBody>
                {filtered.map((dep) => (
                  <TableRow
                    key={dep.id}
                    onClick={() => setInfoDeploymentId(dep.id)}
                    className="cursor-pointer"
                  >
                    {/* Ticking a row must not open its info sheet. */}
                    <TableCell className="w-10" onClick={(e) => e.stopPropagation()}>
                      <div className="flex items-center justify-center">
                        <Checkbox
                          aria-label={t("deployments.page.select", "Select {{folder}}", { folder: dep.folder_basename })}
                          checked={selection.selected.has(dep.id)}
                          onCheckedChange={() => selection.toggle(dep.id)}
                        />
                      </div>
                    </TableCell>
                    <TableCell className="font-medium">
                      <div className="flex items-center gap-2">
                        {isBrokenDeployment(dep) && (
                          <TooltipProvider delayDuration={100}>
                            <Tooltip>
                              <TooltipTrigger asChild>
                                <AlertTriangle className="h-4 w-4 text-destructive shrink-0" />
                              </TooltipTrigger>
                              <TooltipContent className="max-w-xs">
                                {t("deployments.folder.missing", "AddaxAI can't find this folder on disk. It may have been renamed, moved, or is on a disconnected drive. Use the banner at the top of the page to reconnect it.")}
                              </TooltipContent>
                            </Tooltip>
                          </TooltipProvider>
                        )}
                        <span>{dep.folder_basename}</span>
                        {dep.paired_cameras && (
                          <Badge variant="outline" className="shrink-0 font-normal">
                            {t("deployments.badge.paired", "Paired cameras")}
                          </Badge>
                        )}
                      </div>
                    </TableCell>
                    <TableCell className="text-muted-foreground">
                      {dep.site_name}
                    </TableCell>
                    <TableCell className="text-muted-foreground tabular-nums">
                      {formatPeriod(dep.start_date_local, dep.end_date_local)}
                    </TableCell>
                    <TableCell className="text-muted-foreground tabular-nums">{dep.file_count}</TableCell>
                    <TableCell className="text-muted-foreground whitespace-nowrap">
                      {/* A status only: cells in this table show, the row
                          menu and the selection bar act. A paired deployment
                          is two cameras and cannot have reference points. */}
                      {dep.paired_cameras ? "-" : distanceStatusLabel(dep.distance)}
                    </TableCell>
                    <TableCell className="text-muted-foreground max-w-[300px] truncate">
                      {dep.notes ? (dep.notes.length > 50 ? `${dep.notes.slice(0, 50)}…` : dep.notes) : "\u2014"}
                    </TableCell>
                    <TableCell className="max-w-[320px]">
                      <TagPills tags={dep.tags} />
                    </TableCell>
                    <TableCell onClick={(e) => e.stopPropagation()}>
                      <DropdownMenu>
                        <DropdownMenuTrigger asChild>
                          <Button variant="ghost" size="icon" className="h-8 w-8">
                            <MoreVertical className="h-4 w-4" />
                          </Button>
                        </DropdownMenuTrigger>
                        <DropdownMenuContent align="end">
                          <DropdownMenuItem onClick={() => setInfoDeploymentId(dep.id)}>
                            <Info className="mr-2 h-4 w-4" />
                            {t("common.info", "Info")}
                          </DropdownMenuItem>
                          <DropdownMenuItem onClick={() => setEditingDeployment(dep)}>
                            <Pencil className="mr-2 h-4 w-4" />
                            {t("common.edit", "Edit")}
                          </DropdownMenuItem>
                          <DropdownMenuItem
                            onClick={() => setSplittingDeployment({
                              id: dep.id,
                              folder_path: dep.folder_path,
                            })}
                            disabled={!dep.folder_path}
                          >
                            <Scissors className="mr-2 h-4 w-4" />
                            {t("deployments.action.split", "Split")}
                          </DropdownMenuItem>
                          <DropdownMenuItem
                            onClick={() => setDistanceDialogId(dep.id)}
                            disabled={dep.paired_cameras}
                          >
                            <Crosshair className="mr-2 h-4 w-4" />
                            {t("distance.info.points", "Reference points")}
                          </DropdownMenuItem>
                          <DropdownMenuItem
                            onClick={() => void startEstimate([dep.id])}
                            disabled={!needsDistanceRun(dep.distance)}
                          >
                            <Ruler className="mr-2 h-4 w-4" />
                            {t("deployments.action.estimate", "Estimate distances")}
                          </DropdownMenuItem>
                          <DropdownMenuItem
                            className="text-destructive"
                            onClick={() => setDeletingDeployments([{
                              id: dep.id,
                              folder_basename: dep.folder_basename,
                              site_name: dep.site_name,
                              start_date_local: dep.start_date_local,
                            }])}
                          >
                            <Trash2 className="mr-2 h-4 w-4" />
                            {t("common.delete", "Delete")}
                          </DropdownMenuItem>
                        </DropdownMenuContent>
                      </DropdownMenu>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        ) : deployments && deployments.length === 0 ? (
          <Card>
            <CardContent className="flex flex-col items-center justify-center py-12">
              <Tent className="h-12 w-12 mb-3 text-muted-foreground/30" />
              <p className="text-muted-foreground">
                {t("deployments.empty.none", "No deployments yet. Add deployments from the Process page.")}
              </p>
            </CardContent>
          </Card>
        ) : (
          <Card>
            <CardContent className="flex flex-col items-center justify-center py-12">
              <Search className="h-12 w-12 mb-3 text-muted-foreground/30" />
              <p className="text-muted-foreground">{t("deployments.empty.noMatch", "No deployments match your filters.")}</p>
            </CardContent>
          </Card>
        )}
      </main>

      {editingDeployment && (
        <EditDeploymentDialog
          deployment={editingDeployment}
          projectId={projectId}
          hasReferencePoints={
            rows.find((r) => r.id === editingDeployment.id)?.distance.status !== "none"
          }
          open={!!editingDeployment}
          onOpenChange={(open) => !open && setEditingDeployment(null)}
          onSplit={() => {
            const dep = editingDeployment;
            setEditingDeployment(null);
            setSplittingDeployment({
              id: dep.id,
              folder_path: dep.folder_path,
            });
          }}
        />
      )}

      <DeleteDeploymentDialog
        deployments={deletingDeployments}
        projectId={projectId}
        open={deletingDeployments.length > 0}
        onOpenChange={(open) => !open && setDeletingDeployments([])}
        onDeleted={selection.clear}
      />

      <SplitDeploymentDialog
        deployment={splittingDeployment}
        projectId={projectId}
        open={!!splittingDeployment}
        onOpenChange={(open) => !open && setSplittingDeployment(null)}
      />

      <DeploymentInfoSheet
        deploymentId={infoDeploymentId}
        open={infoDeploymentId !== null}
        onOpenChange={(open) => !open && setInfoDeploymentId(null)}
        onEdit={() => {
          if (!infoDeploymentId) return;
          const dep = deploymentsById.get(infoDeploymentId);
          setInfoDeploymentId(null);
          if (dep) setEditingDeployment(dep);
        }}
        onSplit={() => {
          if (!infoDeploymentId) return;
          const dep = deploymentsById.get(infoDeploymentId);
          setInfoDeploymentId(null);
          if (dep) {
            setSplittingDeployment({
              id: dep.id,
              folder_path: dep.folder_path,
            });
          }
        }}
        onDistance={() => {
          setDistanceDialogId(infoDeploymentId);
          setInfoDeploymentId(null);
        }}
        distanceStatus={rows.find((r) => r.id === infoDeploymentId)?.distance ?? null}
        onEstimate={() => {
          if (!infoDeploymentId) return;
          setInfoDeploymentId(null);
          void startEstimate([infoDeploymentId]);
        }}
        onDelete={() => {
          if (!infoDeploymentId) return;
          const row = rows.find((r) => r.id === infoDeploymentId);
          setInfoDeploymentId(null);
          if (row) {
            setDeletingDeployments([{
              id: row.id,
              folder_basename: row.folder_basename,
              site_name: row.site_name,
              start_date_local: row.start_date_local,
            }]);
          }
        }}
      />

      <DistanceReferenceDialog
        deploymentId={distanceDialogId}
        deployment={(() => {
          const row = filtered.find((d) => d.id === distanceDialogId);
          return {
            name: row?.folder_basename ?? "",
            folderPath: row?.folder_path ?? null,
            siteName: row?.site_name ?? "",
          };
        })()}
        hasNext={!!distanceDialogId && nextForReference(filtered, distanceDialogId) !== null}
        onSplit={(() => {
          const dep = distanceDialogId ? deploymentsById.get(distanceDialogId) : undefined;
          if (!dep?.folder_path) return undefined;
          return () => {
            setDistanceDialogId(null);
            setSplittingDeployment({ id: dep.id, folder_path: dep.folder_path });
          };
        })()}
        onClose={({ next }) => {
          // "Save and next deployment": the next row of the table as it is
          // sorted and filtered now.
          setDistanceDialogId(
            next && distanceDialogId ? nextForReference(filtered, distanceDialogId) : null,
          );
        }}
      />

      <ModelSetupDialog
        models={setupModel ? [setupModel.model] : null}
        onClose={(ready) => {
          const pending = setupModel;
          setSetupModel(null);
          if (ready && pending) void startEstimate(pending.deploymentIds);
        }}
      />
    </div>
  );
}

export default DeploymentsPage;

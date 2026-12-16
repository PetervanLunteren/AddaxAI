/**
 * TaxonomySheet — right-side slideout for adding/editing custom labels.
 *
 * Users search GBIF to look up taxonomy, which places the label in
 * the hierarchical filter tree. Suggestion cards auto-fill the five
 * taxonomy fields. Fields can also be edited manually.
 *
 * Supports two modes:
 * - Edit: customLabel prop is a CustomLabelResponse — updates existing entry
 * - Create: customLabel is null — creates a new custom label on save
 */

import { t } from "i18next";
import { useCallback, useEffect, useRef, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Check, Loader2, Pencil, Search } from "lucide-react";
import { toast } from "sonner";
import { cn } from "../../lib/utils";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetFooter,
  SheetHeader,
  SheetTitle,
} from "../ui/sheet";
import { Button } from "../ui/button";
import { Input } from "../ui/input";
import { Label } from "../ui/label";
import { FieldHeader } from "../ui/field-header";
import { projectsApi } from "../../api/projects";
import type {
  CustomLabelResponse,
  CustomLabelUpdate,
  GBIFSuggestion,
} from "../../api/types";
import { invalidateAfterLabelEdit } from "../../lib/invalidate-label-queries";

interface TaxonomySheetProps {
  customLabel: CustomLabelResponse | null;
  projectId: string;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** Pre-filled name for create mode (when customLabel is null). */
  initialName?: string;
  /** Called after a new custom label is created (create mode only). */
  onCreated?: (created: CustomLabelResponse) => void;
}

function hasTaxonomy(entry: CustomLabelResponse | null): boolean {
  if (!entry) return false;
  return !!(
    entry.taxon_class ||
    entry.taxon_order ||
    entry.taxon_family ||
    entry.taxon_genus ||
    entry.taxon_species
  );
}

export function TaxonomySheet({
  customLabel,
  projectId,
  open,
  onOpenChange,
  initialName,
  onCreated,
}: TaxonomySheetProps) {
  const queryClient = useQueryClient();

  const [labelName, setLabelName] = useState("");
  const [gbifQuery, setGbifQuery] = useState("");
  const [taxonClass, setTaxonClass] = useState("");
  const [taxonOrder, setTaxonOrder] = useState("");
  const [taxonFamily, setTaxonFamily] = useState("");
  const [taxonGenus, setTaxonGenus] = useState("");
  const [taxonSpecies, setTaxonSpecies] = useState("");

  const [suggestions, setSuggestions] = useState<GBIFSuggestion[]>([]);
  const [fetching, setFetching] = useState(false);
  const [hasSearched, setHasSearched] = useState(false);

  const [taxonomyExpanded, setTaxonomyExpanded] = useState(false);
  const [selectedGbifKey, setSelectedGbifKey] = useState<number | null>(null);

  const isCreateMode = customLabel === null;
  const isEditing = hasTaxonomy(customLabel);
  const hasTaxonomyFields = !!(taxonClass || taxonOrder || taxonFamily || taxonGenus || taxonSpecies);
  const gbifInputRef = useRef<HTMLInputElement>(null);

  // Reset form when customLabel changes or sheet opens in create mode
  useEffect(() => {
    if (!open) return;
    if (customLabel) {
      setLabelName(customLabel.name);
      setGbifQuery(customLabel.name);
      setTaxonClass(customLabel.taxon_class ?? "");
      setTaxonOrder(customLabel.taxon_order ?? "");
      setTaxonFamily(customLabel.taxon_family ?? "");
      setTaxonGenus(customLabel.taxon_genus ?? "");
      setTaxonSpecies(customLabel.taxon_species ?? "");
    } else {
      setLabelName(initialName ?? "");
      setGbifQuery(initialName ?? "");
      setTaxonClass("");
      setTaxonOrder("");
      setTaxonFamily("");
      setTaxonGenus("");
      setTaxonSpecies("");
    }
    setSuggestions([]);
    setHasSearched(false);
    setTaxonomyExpanded(false);
    setSelectedGbifKey(null);
  }, [customLabel, open, initialName]);

  const fetchSuggestions = useCallback(async (query: string) => {
    const trimmed = query.trim();
    if (!trimmed) {
      setSuggestions([]);
      return;
    }
    setFetching(true);
    try {
      const results = await projectsApi.gbifSuggest(trimmed);
      setSuggestions(results);
      setHasSearched(true);
    } catch {
      toast.error(t("taxonomySheet.gbif.unreachable", "Could not reach GBIF"));
    } finally {
      setFetching(false);
    }
  }, []);

  // Auto-search on mount (when sheet opens with a name)
  useEffect(() => {
    const name = customLabel?.name ?? initialName;
    if (open && name && !hasSearched) {
      fetchSuggestions(name);
    }
  }, [open, customLabel, initialName, hasSearched, fetchSuggestions]);

  const handleGbifSearch = () => {
    fetchSuggestions(gbifQuery);
  };

  const handlePickSuggestion = (s: GBIFSuggestion) => {
    setTaxonClass(s.taxon_class ?? "");
    setTaxonOrder(s.taxon_order ?? "");
    setTaxonFamily(s.taxon_family ?? "");
    setTaxonGenus(s.taxon_genus ?? "");
    setTaxonSpecies(s.taxon_species ?? "");
    setSelectedGbifKey(s.gbif_key);
  };

  const updateMutation = useMutation({
    mutationFn: (data: CustomLabelUpdate) =>
      projectsApi.updateCustomLabel(projectId, customLabel!.id, data),
    onSuccess: () => {
      toast.success(t("taxonomySheet.toast.saved", "Taxonomy saved"));
      invalidateAfterLabelEdit(queryClient, projectId);
      onOpenChange(false);
    },
    onError: () => {
      toast.error(t("taxonomySheet.toast.saveFailed", "Failed to save taxonomy"));
    },
  });

  const createMutation = useMutation({
    mutationFn: async (name: string) => {
      const created = await projectsApi.createCustomLabel(projectId, name);
      // The name is already a model or builtin label: use that row as it
      // is. It has its own taxonomy and is not a custom label to edit.
      if (!created.is_custom) return created;
      // Immediately update taxonomy fields
      const updated = await projectsApi.updateCustomLabel(projectId, created.id, {
        taxon_class: taxonClass || null,
        taxon_order: taxonOrder || null,
        taxon_family: taxonFamily || null,
        taxon_genus: taxonGenus || null,
        taxon_species: taxonSpecies || null,
      });
      return updated;
    },
    onSuccess: (created) => {
      if (!onCreated) {
        toast.success(t("taxonomySheet.toast.created", 'Label "{{name}}" created', { name: created.name }));
      }
      invalidateAfterLabelEdit(queryClient, projectId);
      onCreated?.(created);
      onOpenChange(false);
    },
    onError: () => {
      toast.error(t("taxonomySheet.toast.createFailed", "Failed to create label"));
    },
  });

  const handleSave = () => {
    const trimmedName = labelName.trim();
    if (!trimmedName) {
      toast.error(t("taxonomySheet.toast.nameRequired", "Name is required"));
      return;
    }

    if (isCreateMode) {
      createMutation.mutate(trimmedName);
    } else {
      updateMutation.mutate({
        name: trimmedName !== customLabel?.name ? trimmedName || null : undefined,
        taxon_class: taxonClass || null,
        taxon_order: taxonOrder || null,
        taxon_family: taxonFamily || null,
        taxon_genus: taxonGenus || null,
        taxon_species: taxonSpecies || null,
      });
    }
  };

  const isPending = updateMutation.isPending || createMutation.isPending;

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent
        side="right"
        className="scroll-shade sm:max-w-xl overflow-y-auto"
        // Don't dismiss on outside interaction. This sheet opens out of
        // the relabel command dialog; the two modal layers briefly
        // overlap during the transition, and the first click inside the
        // sheet (e.g. focusing the GBIF input) was being misread as an
        // outside interaction, closing the sheet immediately. Keeping it
        // open on outside-click also avoids losing a half-typed label.
        // Escape and the X / Cancel buttons still close it.
        onInteractOutside={(e) => e.preventDefault()}
      >
        <SheetHeader>
          <SheetTitle>
            {isCreateMode ? t("taxonomySheet.title.add", "Add new label") : isEditing ? t("taxonomySheet.title.edit", "Edit custom label") : t("taxonomySheet.title.addCustom", "Add custom label")}
          </SheetTitle>
          <SheetDescription>
            {isCreateMode
              ? t("taxonomySheet.description.create", "Create a custom label. Taxonomy is optional. Custom labels are shared across all of AddaxAI.")
              : t("taxonomySheet.description.edit", "Edit this custom label. Taxonomy is optional. Changes apply everywhere it is used.")}
          </SheetDescription>
        </SheetHeader>

        <div className="space-y-6 py-4">
          {/* Name */}
          <div className="space-y-2">
            <FieldHeader
              label={<Label htmlFor="label-name">{t("common.name", "Name")}</Label>}
              caption={t("taxonomySheet.name.caption", "Shown on detections and in the label filters.")}
            />
            <Input
              id="label-name"
              value={labelName}
              onChange={(e) => setLabelName(e.target.value)}
              placeholder={t("taxonomySheet.name.example", "e.g. spotted hyena")}
              autoFocus={isCreateMode}
            />
          </div>

          {/* GBIF search */}
          <div className="space-y-2">
            <FieldHeader
              label={<Label htmlFor="gbif-search">{t("taxonomySheet.gbif.label", "GBIF lookup")}</Label>}
              caption={t(
                "taxonomySheet.gbif.caption",
                'Optional. Look up the taxonomy so the label slots into the tree. Scientific names work best, e.g. "Panthera leo" not "lion". Labels like "bait" do not need it.',
              )}
            />
            <div className="flex gap-2">
              <Input
                id="gbif-search"
                ref={gbifInputRef}
                value={gbifQuery}
                onChange={(e) => setGbifQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") handleGbifSearch();
                }}
                placeholder={t("taxonomySheet.gbif.search", "Search taxonomy...")}
              />
              <Button
                variant="outline"
                size="default"
                onClick={handleGbifSearch}
                disabled={fetching || !gbifQuery.trim()}
                className="shrink-0"
              >
                {fetching ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Search className="h-4 w-4" />
                )}
                <span className="ml-1.5">GBIF</span>
              </Button>
            </div>

            {/* Suggestions */}
            {suggestions.length > 0 && (
              <div className="rounded-md border divide-y">
                {suggestions.map((s) => {
                  const isSelected = selectedGbifKey === s.gbif_key;
                  return (
                    <button
                      key={s.gbif_key}
                      type="button"
                      className={cn(
                        "w-full text-left px-2.5 py-2 transition-colors first:rounded-t-md last:rounded-b-md",
                        !isSelected && "hover:bg-accent"
                      )}
                      style={isSelected ? { backgroundColor: "rgba(15, 96, 100, 0.08)" } : undefined}
                      onClick={() => handlePickSuggestion(s)}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-sm">{s.canonical_name}</span>
                        <span className="flex items-center gap-1.5">
                          {isSelected && (
                            <Check className="h-3.5 w-3.5" style={{ color: "var(--primary-ink)" }} />
                          )}
                          <span className="text-[10px] text-muted-foreground shrink-0">
                            {s.rank}
                          </span>
                        </span>
                      </div>
                      <div className="text-[11px] text-muted-foreground">
                        {[s.taxon_class, s.taxon_order, s.taxon_family, s.taxon_genus, s.taxon_species]
                          .filter(Boolean)
                          .join(" › ")}
                      </div>
                    </button>
                  );
                })}
              </div>
            )}

            {hasSearched && !fetching && suggestions.length === 0 && (
              <p className="text-sm text-muted-foreground text-center py-2">
                {t("taxonomySheet.gbif.noResults", "No results found")}
              </p>
            )}
          </div>

          {/* Taxonomy status + editable fields */}
          <div className="space-y-3">
            {(() => {
              const parts = [taxonClass, taxonOrder, taxonFamily, taxonGenus, taxonSpecies].filter(Boolean);
              const hasParts = parts.length > 0;

              return (
                <>
                  {/* Status indicator */}
                  {hasParts ? (
                    <div
                      className="flex items-start gap-2 rounded-md border px-3 py-2"
                      style={{ backgroundColor: "rgba(15, 96, 100, 0.08)", borderColor: "rgba(15, 96, 100, 0.25)" }}
                    >
                      <Check className="h-4 w-4 mt-0.5 shrink-0" style={{ color: "var(--primary-ink)" }} />
                      <div className="min-w-0">
                        <p className="text-sm font-medium" style={{ color: "var(--primary-ink)" }}>{t("taxonomySheet.status.set", "Taxonomy set")}</p>
                        <p className="text-xs truncate" style={{ color: "rgba(15, 96, 100, 0.75)" }}>
                          {parts.join(" › ")}
                        </p>
                      </div>
                      <button
                        type="button"
                        className="ml-auto shrink-0 p-1 rounded transition-colors"
                        style={{ color: "var(--primary-ink)" }}
                        onClick={() => setTaxonomyExpanded(!taxonomyExpanded)}
                      >
                        <Pencil className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ) : (
                    <div className="flex items-center gap-2 rounded-md bg-muted border border-border px-3 py-2">
                      <span className="text-sm text-muted-foreground">
                        {t("taxonomySheet.status.none", "No taxonomy (optional)")}
                      </span>
                      <button
                        type="button"
                        className="ml-auto shrink-0 p-1 rounded hover:bg-muted transition-colors"
                        onClick={() => setTaxonomyExpanded(!taxonomyExpanded)}
                      >
                        <Pencil className="h-3.5 w-3.5 text-muted-foreground" />
                      </button>
                    </div>
                  )}

                  {taxonomyExpanded && (
                    <div className="space-y-3">
                      <div>
                        <label className="text-sm font-medium">{t("taxonomySheet.rank.class", "Class")}</label>
                        <Input
                          value={taxonClass}
                          onChange={(e) => setTaxonClass(e.target.value)}
                          placeholder={t("taxonomySheet.rank.example", "e.g. {{example}}", { example: "Mammalia" })}
                        />
                      </div>
                      <div>
                        <label className="text-sm font-medium">{t("taxonomySheet.rank.order", "Order")}</label>
                        <Input
                          value={taxonOrder}
                          onChange={(e) => setTaxonOrder(e.target.value)}
                          placeholder={t("taxonomySheet.rank.example", "e.g. {{example}}", { example: "Carnivora" })}
                        />
                      </div>
                      <div>
                        <label className="text-sm font-medium">{t("taxonomySheet.rank.family", "Family")}</label>
                        <Input
                          value={taxonFamily}
                          onChange={(e) => setTaxonFamily(e.target.value)}
                          placeholder={t("taxonomySheet.rank.example", "e.g. {{example}}", { example: "Hyaenidae" })}
                        />
                      </div>
                      <div>
                        <label className="text-sm font-medium">{t("taxonomySheet.rank.genus", "Genus")}</label>
                        <Input
                          value={taxonGenus}
                          onChange={(e) => setTaxonGenus(e.target.value)}
                          placeholder={t("taxonomySheet.rank.example", "e.g. {{example}}", { example: "Crocuta" })}
                        />
                      </div>
                      <div>
                        <label className="text-sm font-medium">{t("taxonomySheet.rank.species", "Species")}</label>
                        <Input
                          value={taxonSpecies}
                          onChange={(e) => setTaxonSpecies(e.target.value)}
                          placeholder={t("taxonomySheet.rank.example", "e.g. {{example}}", { example: "Crocuta crocuta" })}
                        />
                      </div>
                    </div>
                  )}
                </>
              );
            })()}
          </div>
        </div>

        <SheetFooter>
          <Button
            onClick={handleSave}
            disabled={isPending || !labelName.trim()}
            className="min-w-[220px]"
          >
            {isPending && (
              <Loader2 className="h-4 w-4 mr-2 animate-spin" />
            )}
            {isCreateMode
              ? (hasTaxonomyFields ? t("taxonomySheet.submit.createWith", "Create with taxonomy") : t("taxonomySheet.submit.createWithout", "Create without taxonomy"))
              : (hasTaxonomyFields ? t("taxonomySheet.submit.saveWith", "Save with taxonomy") : t("taxonomySheet.submit.saveWithout", "Save without taxonomy"))}
          </Button>
        </SheetFooter>
      </SheetContent>
    </Sheet>
  );
}

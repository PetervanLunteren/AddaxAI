/**
 * The form of the "Compare models" page: a folder and two model blocks.
 * Everything else is a new project's default, so there is nothing more to
 * set. Only installed models are offered, and only those that name the
 * animals a detector found, because both models must see the same boxes.
 */

import { t } from "i18next";
import { useState } from "react";
import { useMutation, useQueries, useQuery, useQueryClient } from "@tanstack/react-query";
import { Loader2 } from "lucide-react";
import type { UseFormReturn } from "react-hook-form";

import { comparisonsApi } from "../../api/comparisons";
import { modelsApi } from "../../api/models";
import type { ComparisonRequest } from "../../api/types";
import { useFolderScan } from "../../hooks/useFolderScan";
import { boxesFrom } from "../../lib/box-source";
import { modelsForDataType } from "../../lib/data-type";
import { lacksSpeciesChoice, sideRequest, type SideForm } from "../../lib/model-compare";
import { FolderSelector } from "../analyses/FolderSelector";
import { ModelInfoSheet } from "../models/ModelInfoSheet";
import { Button } from "../ui/button";
import { Callout } from "../ui/callout";
import { Card, CardContent } from "../ui/card";
import { Form, FormControl, FormDescription, FormField, FormItem, FormLabel } from "../ui/form";
import { TooltipProvider } from "../ui/tooltip";
import { WhyOff } from "../ui/why-off";
import { ComparisonSideFields, type CompareForm } from "./ComparisonSideFields";

/** What a side needs before it can run: its model's countries and labels,
 *  and the choice those ask for. */
function useSideCheck(side: SideForm) {
  const geofence = useQuery({
    queryKey: ["model-geofence", side.model_id],
    queryFn: () => modelsApi.getModelGeofence(side.model_id),
    enabled: !!side.model_id,
    staleTime: Infinity,
  });
  const taxonomy = useQuery({
    queryKey: ["taxonomy", side.model_id],
    queryFn: () => modelsApi.getTaxonomy(side.model_id),
    enabled: !!side.model_id,
  });
  const labels = taxonomy.data?.all_classes?.length ?? 0;
  return {
    isReady: !!geofence.data && !taxonomy.isPending,
    error: geofence.error ?? taxonomy.error,
    needsChoice: lacksSpeciesChoice(
      side,
      !!(geofence.data?.has_geofence && geofence.data.countries),
    ),
    excludesAll: labels > 0 && side.excluded_classes.length >= labels,
  };
}

export function ComparisonForm({
  form,
  onStarted,
}: {
  form: UseFormReturn<CompareForm>;
  onStarted: (id: string, request: ComparisonRequest) => void;
}) {
  const queryClient = useQueryClient();
  const [infoModelId, setInfoModelId] = useState<string | null>(null);

  const catalog = useQuery({
    queryKey: ["models", "classification"],
    queryFn: modelsApi.listClassificationModels,
  });
  const comparable = modelsForDataType(catalog.data ?? [], "camera_trap").filter(
    (m) => boxesFrom(m) === "detector",
  );
  const statuses = useQueries({
    queries: comparable.map((m) => ({
      queryKey: ["model-status", m.model_id],
      queryFn: () => modelsApi.getModelStatus(m.model_id),
    })),
  });
  const installed = comparable.filter((_, i) => statuses[i].data?.status === "ready");
  // One model with an unreadable status must not take the others away.
  const statusError = statuses.find((s) => s.error)?.error;
  const isLoading = catalog.isLoading || statuses.some((s) => s.isLoading);

  const { folder, model_a, model_b } = form.watch();
  const { data: scan } = useFolderScan(folder || null);
  const checkA = useSideCheck(model_a);
  const checkB = useSideCheck(model_b);
  const sideError = checkA.error ?? checkB.error;

  const start = useMutation({
    mutationFn: async () => {
      const request = { folder, model_a: sideRequest(model_a), model_b: sideRequest(model_b) };
      return { id: (await comparisonsApi.start(request)).job_id, request };
    },
    onSuccess: ({ id, request }) => onStarted(id, request),
    // Refused because a model is gone: the list must say so too.
    onError: () => queryClient.invalidateQueries({ queryKey: ["model-status"] }),
  });

  const whyOff = !folder
    ? t("compare.form.needsFolder", "Choose a folder first.")
    : scan?.total_count === 0
      ? t("compare.form.emptyFolder", "This folder has no images or videos.")
      : !model_a.model_id || !model_b.model_id
        ? t("compare.form.needsModels", "Choose a species model for both sides.")
        : checkA.needsChoice
          ? t("compare.form.needsSpeciesA", "Choose a country, a taxa list or All labels for model A.")
          : checkB.needsChoice
            ? t("compare.form.needsSpeciesB", "Choose a country, a taxa list or All labels for model B.")
            : checkA.excludesAll || checkB.excludesAll
              ? t("settings.page.oneLabel", "At least one label must remain included")
              : null;
  const canStart = !whyOff && !!scan && checkA.isReady && checkB.isReady && !start.isPending;

  if (isLoading) {
    return (
      <div className="flex items-center gap-3 text-sm text-muted-foreground">
        <Loader2 className="h-4 w-4 animate-spin" />
        {t("compare.form.loading", "Looking for installed models...")}
      </div>
    );
  }
  if (catalog.error) return <Callout variant="error">{catalog.error.message}</Callout>;
  if (installed.length === 0) {
    return statusError ? (
      <Callout variant="error">{statusError.message}</Callout>
    ) : (
      <Callout variant="info">
        {t("compare.form.noModels", "No species model that can be compared is installed yet. Set one up first: choose it in a folder analysis or a project and press the button to prepare it.")}
      </Callout>
    );
  }

  const block = { models: installed, onShowInfo: setInfoModelId };
  return (
    <Form {...form}>
      <form
        className="space-y-6"
        onSubmit={(e) => {
          e.preventDefault();
          if (canStart) start.mutate();
        }}
      >
        <Card>
          <CardContent className="p-6">
            <FormField
              control={form.control}
              name="folder"
              render={({ field }) => (
                <FormItem className="grid grid-cols-2 items-center gap-8 space-y-0">
                  <div className="space-y-1">
                    <FormLabel>{t("folderRun.folder.label", "Folder")}</FormLabel>
                    <FormDescription className="text-sm">
                      {t("compare.form.folderHelp", "The folder with the images or videos to compare the models on. Subfolders are included. Nothing is written to it.")}
                    </FormDescription>
                  </div>
                  <FormControl>
                    <FolderSelector
                      variant="source"
                      value={field.value || null}
                      onChange={(path) => field.onChange(path ?? "")}
                      hideLabel
                      compactScanResult
                    />
                  </FormControl>
                </FormItem>
              )}
            />
          </CardContent>
        </Card>
        <div className="grid items-start gap-6 lg:grid-cols-2">
          <ComparisonSideFields name="model_a" title={t("compare.side.a", "Model A")} {...block} />
          <ComparisonSideFields name="model_b" title={t("compare.side.b", "Model B")} {...block} />
        </div>
        <p className="text-sm text-muted-foreground">
          {t("compare.form.installedOnly", "Only installed models that name the animals a detector finds are listed. You can choose the same model twice with another species selection.")}
        </p>
        {statusError && <Callout variant="error">{statusError.message}</Callout>}
        {sideError && <Callout variant="error">{sideError.message}</Callout>}
        {start.error && <Callout variant="error">{start.error.message}</Callout>}
        <div className="flex justify-end">
          <TooltipProvider>
            <WhyOff reason={whyOff}>
              <Button type="submit" disabled={!canStart}>
                {start.isPending && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
                {t("compare.form.start", "Compare models")}
              </Button>
            </WhyOff>
          </TooltipProvider>
        </div>
      </form>
      <ModelInfoSheet
        modelId={infoModelId}
        open={!!infoModelId}
        onOpenChange={(open) => !open && setInfoModelId(null)}
      />
    </Form>
  );
}

/**
 * One model block of the "Compare models" form: the species model and its
 * species selection, with the fields a project uses. The same model may be
 * in both blocks with another selection.
 */

import { t } from "i18next";
import { useQuery } from "@tanstack/react-query";
import { useFormContext } from "react-hook-form";

import { modelsApi } from "../../api/models";
import type { ModelInfo } from "../../api/types";
import { emptySide, type SideForm } from "../../lib/model-compare";
import { ClassificationModelGroupedItems } from "../models/ClassificationModelGroupedItems";
import { ModelSelect } from "../models/ModelSelect";
import { LabelSelectionField, useLabelSelectionCaption } from "../taxonomy/LabelSelectionField";
import { Card, CardContent, CardHeader, CardTitle } from "../ui/card";
import { FormDescription, FormField, FormItem, FormLabel } from "../ui/form";

export interface CompareForm {
  folder: string;
  model_a: SideForm;
  model_b: SideForm;
}

export function ComparisonSideFields({
  name,
  title,
  models,
  onShowInfo,
}: {
  name: "model_a" | "model_b";
  title: string;
  models: ModelInfo[];
  onShowInfo: (modelId: string) => void;
}) {
  const form = useFormContext<CompareForm>();
  const side = form.watch(name);
  const modelId = side.model_id;
  const selectionCaption = useLabelSelectionCaption(modelId);
  const { data: taxonomy } = useQuery({
    queryKey: ["taxonomy", modelId],
    queryFn: () => modelsApi.getTaxonomy(modelId),
    enabled: !!modelId,
  });
  // Read at the moment of the change: the selection field sets the list,
  // the country and the exclusions one after the other.
  const change = (fields: Partial<SideForm>) =>
    form.setValue(name, { ...form.getValues(name), ...fields }, { shouldDirty: true });

  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-lg">{title}</CardTitle>
      </CardHeader>
      <CardContent className="space-y-6">
        <FormField
          control={form.control}
          name={`${name}.model_id`}
          render={() => (
            <FormItem>
              <FormLabel>{t("compare.form.model", "Species model")}</FormLabel>
              <ModelSelect
                value={modelId}
                onValueChange={(id) => {
                  // Another model has other labels, so its selection starts empty.
                  if (id !== modelId) form.setValue(name, emptySide(id), { shouldDirty: true });
                }}
                models={models}
                placeholder={t("compare.form.selectModel", "Select species model")}
                onShowInfo={() => onShowInfo(modelId)}
              >
                <ClassificationModelGroupedItems models={models} />
              </ModelSelect>
            </FormItem>
          )}
        />
        {taxonomy && (
          <FormItem>
            <FormLabel>{t("folderRun.species.label", "Species selection")}</FormLabel>
            <FormDescription className="text-sm">{selectionCaption}</FormDescription>
            <LabelSelectionField
              modelId={modelId}
              excludedClasses={side.excluded_classes}
              allClasses={taxonomy.all_classes ?? []}
              countryCode={side.country_code}
              stateCode={side.state_code}
              onExclusionChange={(excluded_classes) => change({ excluded_classes })}
              onLocationChange={(country_code, state_code) => change({ country_code, state_code })}
              taxaMapping={side.taxa_mapping}
              onTaxaMappingChange={(taxa_mapping) => change({ taxa_mapping })}
            />
          </FormItem>
        )}
      </CardContent>
    </Card>
  );
}

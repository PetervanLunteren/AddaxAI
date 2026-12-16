/**
 * Create Project Dialog.
 *
 * Following DEVELOPERS.md principles:
 * - Type hints everywhere
 * - Simple, clear validation
 * - Explicit error handling
 */

import { t } from "i18next";
import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useForm, type Resolver } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import * as z from "zod";
import { projectsApi, type ProjectCreate, type ProjectResponse } from "../../api/projects";
import { DEFAULT_COUNTING_THRESHOLD } from "../../lib/confidence";
import { ImageDropZone } from "./ImageDropZone";
import { invalidateModelMetadata, modelsApi } from "../../api/models";
import { useTaskProgress } from "../../hooks/useTaskProgress";
import { useModelPrepare } from "../../hooks/useModelPrepare";
import { ModelStatusBadge } from "./ModelStatusBadge";
import { ModelPreparationView } from "./ModelPreparationView";
import { ModelPreparationErrorView } from "./ModelPreparationErrorView";
import { Button } from "../ui/button";
import { SelectItem } from "../ui/select";
import { ClassificationModelGroupedItems } from "../models/ClassificationModelGroupedItems";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "../ui/dialog";
import {
  Form,
  FormControl,
  FormField,
  FormItem,
  FormLabel,
  FormMessage,
} from "../ui/form";
import { Input } from "../ui/input";
import { Textarea } from "../ui/textarea";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "../ui/tooltip";
import { ModelInfoSheet } from "../models/ModelInfoSheet";
import {
  LabelSelectionField,
  useLabelSelectionCaption,
} from "../taxonomy/LabelSelectionField";
import {
  clearSpeciesSelection,
  SPECIES_CHOICE_REQUIRED,
  taxaMappingField,
  toApiCountryCode,
} from "../../lib/speciesSelection";
import { ModelSelect } from "../models/ModelSelect";
import { ModelSelectItem } from "../models/ModelSelectItem";
import { toApiModelId } from "@/lib/model-id";
import { NoClassifierNotice } from "../models/NoClassifierNotice";
import { FieldHeader } from "../ui/field-header";
import {
  loadLastUsedSettings,
  saveLastUsedSettings,
} from "../../lib/folderRunSettings";
import {
  fitFormToDataType,
  DEFAULT_DETECTOR,
  dataTypeOf,
  getDataType,
  modelsForDataType,
  useDataType,
} from "../../lib/data-type";
import { SETTING_CAPTIONS } from "../../lib/settingCaptions";
import { modelWithoutDetector } from "../../lib/box-source";
import { NoDetectorNotice } from "../models/NoDetectorNotice";
import { projectDescriptionField } from "./project-form";

const projectSchema = z.object({
  name: z.string().min(1, t("projectForm.name.required", "Project name is required")).max(100, t("projectForm.name.tooLong", "Name too long")),
  description: projectDescriptionField,
  detection_model_id: z.string().min(1, t("projectForm.detector.required", "Detection model is required")),
  classification_model_id: z.string().nullable().optional(),
  embedding_model_id: z.string().nullable(),
  excluded_classes: z.array(z.string()),
  taxa_mapping: taxaMappingField,
  country_code: z.string().optional().nullable(),
  state_code: z.string().optional().nullable(),
  counting_threshold: z.number().min(0).max(1),
  sequence_smoothing: z.boolean(),
  smoothing_strength: z.enum(["mild", "normal", "aggressive"]),
  taxonomic_rollup: z.boolean(),
  independence_interval: z.number().min(0),
});

interface CreateProjectDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

export function CreateProjectDialog({
  open,
  onOpenChange,
}: CreateProjectDialogProps) {
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const [imageFile, setImageFile] = useState<File | null>(null);
  // The details sheet serves the detector and the classifier. The id is
  // kept apart from `open` so the sheet keeps its content while closing.
  const [showModelInfo, setShowModelInfo] = useState(false);
  const [infoModelId, setInfoModelId] = useState<string | null>(null);
  const showInfoFor = (modelId: string | null) => {
    setInfoModelId(modelId);
    setShowModelInfo(true);
  };

  // Model preparation state
  type DialogStage = "form" | "preparing" | "error";
  const [stage, setStage] = useState<DialogStage>("form");
  // Which model the prep overlay is for: the detector or the classifier.
  const [preparingModelId, setPreparingModelId] = useState<string | null>(null);
  const [preparingTaskId, setPreparingTaskId] = useState<string | null>(null);
  const [preparationError, setPreparationError] = useState<string | null>(null);
  // Always set alongside preparationError, so a kind cannot outlive the
  // failure it described. Undefined for anything but a named cause.
  const [preparationErrorKind, setPreparationErrorKind] = useState<
    string | undefined
  >(undefined);

  // Fetch available models (already sorted by the backend)
  const { data: detectionModels = [], isSuccess: detectionModelsLoaded } = useQuery({
    queryKey: ["models", "detection"],
    queryFn: () => modelsApi.listDetectionModels(),
    enabled: open,
  });
  const { data: classificationModels = [], isSuccess: classificationModelsLoaded } =
    useQuery({
      queryKey: ["models", "classification"],
      queryFn: () => modelsApi.listClassificationModels(),
      enabled: open,
    });

  // Pre-fill the model + species selection from the last analysis (project or
  // folder run) via the shared last-used-settings store. Read once so
  // re-renders don't churn it. Falls back to the cold defaults on first run.
  // The stored classification model is validated against the catalog once it
  // loads (effect below).
  const [lastSelection] = useState(loadLastUsedSettings);

  const form = useForm<ProjectCreate>({
    resolver: zodResolver(projectSchema) as unknown as Resolver<ProjectCreate>,
    defaultValues: {
      name: "",
      description: "",
      detection_model_id:
        lastSelection?.detection_model_id ?? DEFAULT_DETECTOR[getDataType()],
      classification_model_id: lastSelection?.classification_model_id ?? null,
      // eslint-disable-next-line i18next/no-literal-string -- a model id
      embedding_model_id: lastSelection?.embedding_model_id ?? "DINOV2-VITS14",
      excluded_classes: lastSelection?.excluded_classes ?? [],
      taxa_mapping: null,
      country_code: lastSelection?.country_code ?? null,
      state_code: lastSelection?.state_code ?? null,
      counting_threshold: DEFAULT_COUNTING_THRESHOLD,
      sequence_smoothing: true,
      smoothing_strength: "normal" as const,
      taxonomic_rollup: true,
      independence_interval: 1800, // Will be converted from minutes in UI
    },
  });

  // A new project starts on the user's data type: once both model lists
  // are in, swap any pre-filled model that does not fit it. Once per
  // opening; the pre-filled models come from the last project made.
  const appliedDataTypeRef = useRef(false);
  useEffect(() => {
    if (!open) {
      appliedDataTypeRef.current = false;
      return;
    }
    if (appliedDataTypeRef.current) return;
    if (!detectionModelsLoaded || !classificationModelsLoaded) return;
    appliedDataTypeRef.current = true;
    fitFormToDataType(getDataType(), form, {
      detectors: detectionModels,
      classifiers: classificationModels,
    });
  }, [
    open,
    detectionModelsLoaded,
    classificationModelsLoaded,
    detectionModels,
    classificationModels,
    form,
  ]);

  const storedDataType = useDataType();
  const detectionModelId = form.watch("detection_model_id");
  const detectionModel = detectionModels.find((m) => m.model_id === detectionModelId);
  // The form's data type is its detector's; the preference stands in
  // until the detector list has loaded.
  const dataType = dataTypeOf(detectionModel) ?? storedDataType;
  const classifiersForType = modelsForDataType(classificationModels, dataType);

  const { data: detectionModelStatus } = useQuery({
    queryKey: ["model-status", detectionModelId],
    queryFn: () => modelsApi.getModelStatus(detectionModelId),
    enabled: !!detectionModelId && open,
  });

  // Watch classification model changes
  const classificationModelId = form.watch("classification_model_id");
  const hasClassificationModel = !!classificationModelId && classificationModelId !== "none";
  // Without a separate detector (a full-image model, or one that detects
  // by itself) a notice stands in for the detector picker, as on the
  // other two setup forms (lib/box-source.ts).
  const noDetectorModel = modelWithoutDetector(
    classificationModels.find((m) => m.model_id === classificationModelId),
  );
  const labelCaption = useLabelSelectionCaption(
    hasClassificationModel ? classificationModelId! : "",
  );

  // Label selection state
  const excludedClasses = form.watch("excluded_classes") ?? [];

  // Fetch taxonomy for selected classification model
  const { data: taxonomy } = useQuery({
    queryKey: ["taxonomy", classificationModelId],
    queryFn: () => modelsApi.getTaxonomy(classificationModelId!),
    enabled: hasClassificationModel && open,
  });

  // Same query (and cache entry) as LabelSelectionField uses internally.
  // Needed to know whether the selected classifier is geofenced, which
  // makes the country choice a required field on submit.
  const { data: clsGeofence } = useQuery({
    queryKey: ["model-geofence", classificationModelId],
    queryFn: () => modelsApi.getModelGeofence(classificationModelId!),
    enabled: hasClassificationModel && open,
    staleTime: Infinity,
  });
  const requiresCountryChoice =
    hasClassificationModel &&
    !!clsGeofence?.has_geofence &&
    !!clsGeofence?.countries;

  // Fetch model status when model is selected
  const { data: modelStatus } = useQuery({
    queryKey: ["model-status", classificationModelId],
    queryFn: () => modelsApi.getModelStatus(classificationModelId!),
    enabled: !!classificationModelId && classificationModelId !== "none" && open,
  });

  // A sticky classification model that is no longer installed would leave the
  // form pointing at a dead id. Once the catalog loads, drop it (and its
  // region/exclusions) back to "no classification model".
  useEffect(() => {
    if (!open || classificationModels.length === 0) return;
    const cur = form.getValues("classification_model_id");
    if (cur && cur !== "none" && !classificationModels.some((m) => m.model_id === cur)) {
      form.setValue("classification_model_id", null);
      clearSpeciesSelection(form.setValue);
    }
  }, [open, classificationModels, form]);

  // WebSocket progress tracking for model preparation
  const { progress, message, cancel } = useTaskProgress({
    taskId: preparingTaskId,
    onComplete: () => {
      invalidateModelMetadata(queryClient, preparingModelId);
      setPreparingTaskId(null);
      setStage("form");
    },
    onError: (error, kind) => {
      setPreparationError(error);
      setPreparationErrorKind(kind);
      setStage("error");
      setPreparingTaskId(null);
    },
    onCancelled: () => {
      // Backend confirmed the cancel (subprocess killed, partial cleaned).
      setPreparingTaskId(null);
      setStage("form");
    },
  });

  const createMutation = useMutation({
    // ALL is a form-only sentinel; the API knows ISO codes or null. The
    // mapping happens here (not at the mutate call) so onSuccess still
    // sees the raw variables and stores the explicit choice in the
    // last-used settings.
    mutationFn: (data: ProjectCreate) =>
      projectsApi.create({
        ...data,
        country_code: toApiCountryCode(data.country_code),
        // "none" is a form-only sentinel; the API knows model ids or
        // null. Without this a detection-only project is created with
        // the string "none" as its classifier.
        classification_model_id: toApiModelId(data.classification_model_id),
        embedding_model_id: toApiModelId(data.embedding_model_id),
      }),
    onSuccess: async (newProject: ProjectResponse, variables: ProjectCreate) => {
      if (imageFile) {
        try {
          await projectsApi.uploadThumbnail(newProject.id, imageFile);
        } catch (e) {
          // Project was created, image upload failed. Not critical.
          console.error("Failed to upload project image:", e);
        }
      }
      // Remember this model + species selection so the next project / folder
      // run pre-fills it. Only this subset is written; folder-run-only params
      // in the shared store are left untouched. "none" is normalised to null
      // so the store's canonical "no model" value is null.
      saveLastUsedSettings({
        detection_model_id: variables.detection_model_id,
        classification_model_id: toApiModelId(variables.classification_model_id),
        embedding_model_id: toApiModelId(variables.embedding_model_id),
        country_code: variables.country_code ?? null,
        state_code: variables.state_code ?? null,
        excluded_classes: variables.excluded_classes,
      });
      queryClient.invalidateQueries({ queryKey: ["projects"] });
      form.reset();
      setImageFile(null);
      onOpenChange(false);
      // Drop the user straight into the new project so the next step is
      // obvious. An empty project redirects to the Analyses page (see
      // ProjectIndexRoute), which is exactly "add a deployment / analyze".
      navigate(`/projects/${newProject.id}`);
    },
    onError: (error: Error) => {
      console.error("Failed to create project:", error);
      form.setError("root", {
        message: error.message || t("projects.create.failed", "Failed to create project"),
      });
    },
  });

  // Model preparation, for the detector or the classifier
  const { prepare, agplDialog } = useModelPrepare({
    onStarted: (modelId, taskId) => {
      setPreparingModelId(modelId);
      setPreparingTaskId(taskId);
      setStage("preparing");
    },
    onError: (modelId, message) => {
      setPreparingModelId(modelId);
      setPreparationError(message || t("projectForm.prepare.startFailed", "Failed to start model preparation"));
      setPreparationErrorKind(undefined);
      setStage("error");
    },
  });
  const handlePrepareModel = (modelId: string | null | undefined) => {
    if (modelId) void prepare(modelId);
  };

  // Handler for canceling preparation. Sends a real cancel over the
  // WebSocket; the worker kills its subprocess and replies with a
  // "cancelled" terminal event, which onCancelled handles. We keep the
  // taskId mounted so the socket stays open to deliver the cancel.
  const handleCancelPreparation = () => {
    cancel();
  };

  // Handler for retrying after error
  const handleRetryPreparation = () => {
    setPreparationError(null);
    handlePrepareModel(preparingModelId);
  };

  const onSubmit = (data: ProjectCreate) => {
    // Geofenced classifiers require an explicit location choice: a
    // country, or knowingly "All labels". Enforced here rather than in
    // the zod schema because the requirement depends on the selected
    // model's geofence, which lives in a query, not in the form data.
    if (requiresCountryChoice && data.country_code == null && !data.taxa_mapping) {
      form.setError("country_code", {
        type: "required",
        message: SPECIES_CHOICE_REQUIRED,
      });
      return;
    }
    // No timezone is sent: a new project starts with none and the backend
    // auto-derives the camera timezone from the first site's coordinates
    // (the authoritative source for the sun-based insights). The browser's
    // zone is the wrong guess for remote cameras, so we no longer use it.
    // Users can still set it explicitly in Project settings.
    createMutation.mutate(data);
  };

  // The model the preparation view is about
  const preparingModel = [...detectionModels, ...classificationModels].find(
    (m) => m.model_id === preparingModelId,
  );

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent
        className="max-w-xl max-h-[90vh] overflow-y-auto"
        // Lock the modal down while a model is preparing (or the prep
        // errored) so a stray outside-click can't discard an in-progress
        // install. The form stage stays freely dismissable.
        nonDismissable={stage !== "form"}
      >
        {/* Form View */}
        {stage === "form" && (
          <>
            <DialogHeader>
              <DialogTitle>{t("projects.create.title", "Create new project")}</DialogTitle>
              <DialogDescription>
                {t("projects.create.help", "A project is a workspace you come back to and keep adding to. Add where the footage came from, and AddaxAI builds dashboards, maps and trends that grow with every folder.")}
              </DialogDescription>
            </DialogHeader>

            <Form {...form}>
          <form onSubmit={form.handleSubmit(onSubmit)} className="space-y-6">
            <TooltipProvider>
              <FormField
                control={form.control}
                name="name"
                render={({ field }) => (
                  <FormItem>
                    <FormLabel>{t("projectForm.name.label", "Project name")}</FormLabel>
                    <FormControl>
                      <Input placeholder={t("projects.create.namePlaceholder", "e.g., Kenya survey 2026")} {...field} />
                    </FormControl>
                    <FormMessage />
                  </FormItem>
                )}
              />

              <FormField
                control={form.control}
                name="description"
                render={({ field }) => (
                  <FormItem>
                    <FormLabel>{t("projectForm.description.label", "Description")}</FormLabel>
                    <FormControl>
                      <Textarea
                        placeholder={t("projectForm.description.placeholder", "Notes about purpose, location, team members, etc.")}
                        className="resize-y"
                        rows={2}
                        maxLength={500}
                        {...field}
                        value={field.value ?? ""}
                      />
                    </FormControl>
                    <div className="flex items-center justify-between">
                      <FormMessage />
                      <p className={`text-xs ${
                        (field.value?.length || 0) > 450
                          ? "text-warning-ink"
                          : "text-muted-foreground"
                      }`}>
                        {field.value?.length || 0} / 500
                      </p>
                    </div>
                  </FormItem>
                )}
              />

              <FormField
                control={form.control}
                name="detection_model_id"
                render={({ field }) => (
                  <FormItem>
                    <FieldHeader
                      label={<FormLabel>{t("projectForm.detector.label", "Detection model")}</FormLabel>}
                      caption={SETTING_CAPTIONS.detectionModel}
                    />
                    {noDetectorModel ? (
                      <NoDetectorNotice model={noDetectorModel} />
                    ) : (
                      <>
                        <ModelSelect
                          value={field.value}
                          onValueChange={field.onChange}
                          models={detectionModels}
                          placeholder={t("projectForm.detector.select", "Select detection model")}
                          onShowInfo={() => showInfoFor(field.value)}
                        >
                          {modelsForDataType(detectionModels, dataType).map((m) => (
                            <ModelSelectItem key={m.model_id} model={m} />
                          ))}
                        </ModelSelect>
                        {/* Offered, not required: a detector needs nothing at
                            creation (the classifier does, for its species
                            list), and the Analyses page checks every model is
                            ready before a run. */}
                        {detectionModelStatus && (
                          <ModelStatusBadge
                            status={detectionModelStatus}
                            onPrepare={() => handlePrepareModel(detectionModelId)}
                            isPreparing={false}
                          />
                        )}
                      </>
                    )}
                    <FormMessage />
                  </FormItem>
                )}
              />

              <FormField
                control={form.control}
                name="classification_model_id"
                render={({ field }) => (
                  <FormItem>
                    <FieldHeader
                      label={<FormLabel>{t("projectForm.classifier.label", "Classification model")}</FormLabel>}
                      caption={SETTING_CAPTIONS.classificationModel}
                    />
                    {classifiersForType.length === 0 ? (
                      <NoClassifierNotice noneAvailable />
                    ) : (
                      <>
                        <ModelSelect
                          value={field.value ?? "none"}
                          onValueChange={(val) => {
                            if (val !== field.value) clearSpeciesSelection(form.setValue);
                            field.onChange(val);
                          }}
                          models={classificationModels}
                          placeholder={t("projectForm.classifier.select", "Select classification model")}
                          noneValue="none"
                          noneLabel={t("projectForm.classifier.none", "No classification model")}
                          onShowInfo={() => showInfoFor(field.value ?? null)}
                        >
                          <SelectItem value="none">
                            ∅ {t("projectForm.classifier.none", "No classification model")}
                            <br />
                            <span className="text-xs text-muted-foreground">{t("projectForm.classifier.noneHelp", "Run animal detector only, identify species manually")}</span>
                          </SelectItem>
                          <ClassificationModelGroupedItems models={classifiersForType} />
                        </ModelSelect>

                        {/* Field status kept inside the FormItem so it sits tight
                            to the dropdown (space-y-2) instead of the form's
                            larger space-y-6 gap. The prep "bar" (model selected)
                            and the detector-only notice (none selected) share this
                            slot, so the spacing is the same whether or not the bar
                            is there. */}
                        {classificationModelId && modelStatus && (
                          <ModelStatusBadge
                            status={modelStatus}
                            onPrepare={() => handlePrepareModel(classificationModelId)}
                            isPreparing={false}
                          />
                        )}
                        {!hasClassificationModel && <NoClassifierNotice />}
                      </>
                    )}
                    <FormMessage />
                  </FormItem>
                )}
              />

              {/* Label selection */}
              {hasClassificationModel && taxonomy && (
                <FormItem>
                  <FieldHeader
                    label={<FormLabel>{t("projectForm.labels.label", "Label selection")}</FormLabel>}
                    caption={labelCaption}
                  />
                  <LabelSelectionField
                    modelId={classificationModelId}
                    excludedClasses={excludedClasses}
                    allClasses={taxonomy.all_classes ?? []}
                    countryCode={form.watch("country_code")}
                    stateCode={form.watch("state_code")}
                    onExclusionChange={(classes) => {
                      form.setValue("excluded_classes", classes, { shouldDirty: true });
                    }}
                    onLocationChange={(country, state) => {
                      form.clearErrors("country_code");
                      form.setValue("country_code", country, { shouldDirty: true });
                      form.setValue("state_code", state, { shouldDirty: true });
                    }}
                    taxaMapping={form.watch("taxa_mapping")}
                    onTaxaMappingChange={(mapping) => {
                      form.clearErrors("country_code");
                      form.setValue("taxa_mapping", mapping, { shouldDirty: true });
                    }}
                    error={form.formState.errors.country_code?.message}
                  />
                </FormItem>
              )}

              <ImageDropZone
                value={imageFile}
                existingUrl={null}
                onChange={setImageFile}
              />

              {form.formState.errors.root && (
                <p className="text-sm font-medium text-destructive">
                  {form.formState.errors.root.message}
                </p>
              )}

              <DialogFooter>
                <Button
                  type="button"
                  variant="outline"
                  onClick={() => onOpenChange(false)}
                >
                  {t("common.cancel", "Cancel")}
                </Button>
                <Tooltip>
                  <TooltipTrigger asChild>
                    <span>
                      <Button
                        type="submit"
                        disabled={
                          createMutation.isPending ||
                          (!!classificationModelId && classificationModelId !== "none" && modelStatus?.status !== "ready")
                        }
                      >
                        {createMutation.isPending ? t("projects.create.creating", "Creating...") : t("projects.create.submit", "Create project")}
                      </Button>
                    </span>
                  </TooltipTrigger>
                  {!!classificationModelId && classificationModelId !== "none" && modelStatus?.status !== "ready" && (
                    <TooltipContent>
                      <p>{t("projectForm.prepare.needed", "Model needs preparing first")}</p>
                    </TooltipContent>
                  )}
                </Tooltip>
              </DialogFooter>
            </TooltipProvider>
          </form>
        </Form>
          </>
        )}

        {/* Preparing View */}
        {stage === "preparing" && preparingModel && (
          <ModelPreparationView
            modelName={preparingModel.friendly_name}
            modelEmoji={preparingModel.emoji}
            progress={progress}
            message={message}
            onCancel={handleCancelPreparation}
          />
        )}

        {/* Error View */}
        {stage === "error" && (
          <ModelPreparationErrorView
            errorMessage={preparationError || t("projectForm.prepare.unknownError", "Unknown error occurred")}
            errorKind={preparationErrorKind}
            onRetry={handleRetryPreparation}
            onCancel={() => setStage("form")}
          />
        )}
      </DialogContent>

      {/* Model Info Sheet */}
      <ModelInfoSheet
        modelId={infoModelId}
        open={showModelInfo}
        onOpenChange={setShowModelInfo}
      />
      {agplDialog}
    </Dialog>
  );
}

/**
 * Step 2: Configure analysis.
 *
 * The folder picker stays on Step 1; this step is the single place
 * where every run-time knob lives AND where the analysis actually
 * kicks off — the dedicated
 * "Analysis" step was merged in (it was a dead page hosting a single
 * start button before the modal opened).
 *
 * Main fields (always visible):
 * - Detection model + status badge. The two model pickers offer the
 *   models of the user's data type only (lib/data-type.ts), which is
 *   set at first-run setup and in View -> Data type
 * - Classification model ("Model details" link + status badge + grouped
 *   items), or a notice when the data type has no classifier
 * - Label selection (LabelSelectionField with country / state
 *   geofilter), only when a classifier is picked
 *
 * Advanced (collapsed by default; defaults are tuned for the common
 * case):
 * - Detection / classification / embedding batch sizes (BatchSizeRow)
 * - Embedding model + status badge
 * - Video frame rate
 *
 * The retroactive analysis settings (independence interval, smoothing,
 * taxonomic rollup) have no UI here; they live on the Labels step's
 * analysis panel. The form still carries their values (seeded from the
 * last run via localStorage) so the initial analysis applies them.
 *
 * Start analysis: PATCH the project row, then POST
 * /api/deployment-queue/process, then open ``RunQueueModal`` (the
 * single source of truth for the run-progress + terminal-state UI
 * shared with research-projects mode). The modal's terminal footer
 * is overridden so the user gets a "Continue" button that bumps the
 * folder-run step to "labels" and navigates forward.
 *
 * Model preparation lives on this step: each picker has a status
 * badge that opens an inline prep overlay.
 * ``Start analysis`` is disabled until every selected model reports
 * ready, so download / env-build failures surface here and never
 * reach the worker.
 */

import { t } from "i18next";
import { useEffect, useRef, useState } from "react";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useNavigate } from "react-router-dom";
import * as z from "zod";
import {
  ArrowRight,
  ChevronDown,
  Loader2,
  RotateCcw,
  Sparkles,
  Tag,
} from "lucide-react";

import { Button } from "../../components/ui/button";
import { NextStepRow } from "../../components/ui/next-step-row";
import { Callout } from "../../components/ui/callout";
import {
  ADVANCED_SETTINGS_DEFAULTS,
  MEDIA_FILTER_OPTIONS,
  VIDEO_FPS_OPTIONS,
  advancedNonDefaultKeys,
  restoreAdvancedDefaults,
} from "../../lib/advancedSettingsDefaults";
import { Card, CardContent } from "../../components/ui/card";
import { Switch } from "../../components/ui/switch";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "../../components/ui/collapsible";
import { Dialog, DialogContent } from "../../components/ui/dialog";
import {
  Form,
  FormControl,
  FormDescription,
  FormField,
  FormLabel,
  FormMessage,
} from "../../components/ui/form";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "../../components/ui/select";
import { DEFAULT_CLASSIFICATION_GATE,
  formatConfidencePct,
} from "../../lib/confidence";
import { ConfidenceSlider } from "../../components/ui/confidence-slider";
import { SETTING_CAPTIONS } from "../../lib/settingCaptions";
import { boxesFrom, modelWithoutDetector } from "../../lib/box-source";
import { NoDetectorNotice } from "../../components/models/NoDetectorNotice";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "../../components/ui/tooltip";

import { BatchSizeRow } from "../../components/analyses/BatchSizeRow";
import { SettingRow } from "../../components/analyses/SettingRow";
import { ImageSizeRow } from "../../components/analyses/ImageSizeRow";
import { FolderSelector } from "../../components/analyses/FolderSelector";
import { RunQueueModal } from "../../components/analyses/RunQueueModal";
import { CompletedRunNotice } from "../../components/folder-run/CompletedRunNotice";
import { RecentRunsDialog } from "../../components/folder-run/RecentRunsDialog";
import { DatetimeOffsetModal } from "../../components/analyses/DatetimeOffsetModal";
import { RerunConfirmDialog } from "../../components/folder-run/RerunConfirmDialog";
import { StepHeader } from "../../components/folder-run/StepHeader";
import { ClassificationModelGroupedItems } from "../../components/models/ClassificationModelGroupedItems";
import { ModelSelectItem } from "../../components/models/ModelSelectItem";
import { ModelInfoSheet } from "../../components/models/ModelInfoSheet";
import { ModelPreparationErrorView } from "../../components/projects/ModelPreparationErrorView";
import { ModelPreparationView } from "../../components/projects/ModelPreparationView";
import { useModelPrepare } from "../../hooks/useModelPrepare";
import { Badge } from "../../components/ui/badge";
import { ModelStatusBadge } from "../../components/projects/ModelStatusBadge";
import {
  LabelSelectionField,
  useLabelSelectionCaption,
} from "../../components/taxonomy/LabelSelectionField";
import {
  clearSpeciesSelection,
  SPECIES_CHOICE_REQUIRED,
  taxaMappingField,
  toApiCountryCode,
} from "../../lib/speciesSelection";
import { ModelSelect } from "../../components/models/ModelSelect";
import { NoClassifierNotice } from "../../components/models/NoClassifierNotice";
import {
  dataTypeOf,
  fitFormToDataType,
  getDataType,
  modelsForDataType,
  useDataType,
} from "../../lib/data-type";

import { useFolderScan } from "../../hooks/useFolderScan";
import { useTaskProgress } from "../../hooks/useTaskProgress";

import {
  loadLastUsedSettings,
  saveLastUsedSettings,
} from "../../lib/folderRunSettings";

import { deploymentQueueApi } from "../../api/deployment-queue";
import {
  folderRunsApi,
  type FolderRunCreate,
} from "../../api/folder-runs";
import { invalidateModelMetadata, modelsApi } from "../../api/models";
import { projectsApi, projectQueryOptions } from "../../api/projects";

import { useFolderRun } from "./FolderRunLayout";

const NO_CLASSIFIER = "none";
const NO_EMBEDDING = "none";
// Default embedding model for brand-new users (no saved settings yet).
// Returning users get their last-used choice from localStorage, and
// resumed runs seed from the project row.
const DEFAULT_EMBEDDING = "DINOV2-VITS14";

const settingsSchema = z.object({
  folder_path: z.string().min(1, t("folderRun.folder.required", "Pick a folder")),
  detection_model_id: z.string().min(1),
  classification_model_id: z.string().nullable(),
  embedding_model_id: z.string().nullable(),
  excluded_classes: z.array(z.string()),
  taxa_mapping: taxaMappingField,
  country_code: z.string().nullable(),
  state_code: z.string().nullable(),
  detection_batch_size: z.number().int().min(1).max(256).nullable(),
  classification_batch_size: z.number().int().min(1).max(256).nullable(),
  embedding_batch_size: z.number().int().min(1).max(256).nullable(),
  video_fps: z.number().min(0.1).max(10),
  media_filter: z.enum(["all", "images", "videos"]),
  detection_augment: z.boolean(),
  detection_image_size: z.number().int().nullable(),
  classification_gate: z.number().min(0.01).max(1),
  sequence_smoothing: z.boolean(),
  smoothing_strength: z.enum(["mild", "normal", "aggressive"]),
  taxonomic_rollup: z.boolean(),
  independence_interval: z.number().int().min(0),
});

type SettingsFormData = z.infer<typeof settingsSchema>;

type PrepStage = "form" | "preparing" | "error";

/**
 * Read a `?path=<folder>` query param. The desktop launcher
 * (`AddaxAI.exe --timelapse <folder>`, used by Timelapse Analyser) opens
 * a brand-new folder run with this set so the folder picker starts
 * pre-filled. Returns "" when absent.
 */
function readQueryFolder(): string {
  return new URLSearchParams(window.location.search).get("path") ?? "";
}

export function FolderRunModelStep() {
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { runId, run, isLoading } = useFolderRun();

  // Model preparation state — mirrors CreateProjectDialog.
  const [prepStage, setPrepStage] = useState<PrepStage>("form");
  const [preparingModelId, setPreparingModelId] = useState<string | null>(null);
  const [preparingTaskId, setPreparingTaskId] = useState<string | null>(null);
  const [preparationError, setPreparationError] = useState<string | null>(null);
  const [preparationErrorKind, setPreparationErrorKind] = useState<
    string | undefined
  >(undefined);

  const [showDetInfo, setShowDetInfo] = useState(false);
  const [showClsInfo, setShowClsInfo] = useState(false);
  const [showEmbInfo, setShowEmbInfo] = useState(false);
  const [advancedOpen, setAdvancedOpen] = useState(false);

  // Run-modal state — populated when Start analysis kicks off the
  // worker. RunQueueModal handles the whole running + terminal-state
  // flow (single source of truth shared with research-projects mode).
  const [runState, setRunState] = useState<
    { jobIds: string[]; queueEntryIds: string[] } | null
  >(null);

  // KISS lifecycle: modal == running run. When the server reports an
  // active analysis job for this folder run (refresh / navigation back
  // mid-analysis), re-attach the progress modal so the user lands back
  // on it instead of a stale Setup form. The effect is keyed on the
  // job id so closing the modal after the run finishes (which
  // invalidates the folder-run query and flips active_job_id to null)
  // does not immediately reopen it.
  useEffect(() => {
    const jobId = run?.active_job_id;
    const queueEntryId = run?.queue_entry?.id;
    if (!jobId || !queueEntryId) return;
    setRunState((prev) => {
      if (prev && prev.jobIds[0] === jobId) return prev;
      return { jobIds: [jobId], queueEntryIds: [queueEntryId] };
    });
  }, [run?.active_job_id, run?.queue_entry?.id]);

  const { data: detectionModels = [], isLoading: detectionModelsLoading } =
    useQuery({
      queryKey: ["models", "detection"],
      queryFn: modelsApi.listDetectionModels,
    });
  const {
    data: classificationModels = [],
    isLoading: classificationModelsLoading,
  } = useQuery({
    queryKey: ["models", "classification"],
    queryFn: modelsApi.listClassificationModels,
  });
  const { data: embeddingModels = [], isLoading: embeddingModelsLoading } =
    useQuery({
      queryKey: ["models", "embedding"],
      queryFn: modelsApi.listEmbeddingModels,
    });

  const form = useForm<SettingsFormData>({
    resolver: zodResolver(settingsSchema),
    mode: "onSubmit",
    reValidateMode: "onSubmit",
    defaultValues: {
      folder_path: "",
      // eslint-disable-next-line i18next/no-literal-string -- a model id
      detection_model_id: "MD5A-0-0",
      classification_model_id: NO_CLASSIFIER,
      embedding_model_id: DEFAULT_EMBEDDING,
      excluded_classes: [],
      taxa_mapping: null,
      country_code: null,
      state_code: null,
      detection_batch_size: null,
      classification_batch_size: null,
      embedding_batch_size: null,
      video_fps: ADVANCED_SETTINGS_DEFAULTS.video_fps,
      media_filter: "all",
      detection_augment: false,
      detection_image_size: null,
      classification_gate: DEFAULT_CLASSIFICATION_GATE,
      sequence_smoothing: true,
      smoothing_strength: "normal",
      taxonomic_rollup: true,
      independence_interval: 1800,
    },
  });

  // Seed from the project row so resume lands on the user's prior
  // selection rather than the bare defaults. The folder path comes
  // from the queue entry; we prefill exactly once so the user can
  // clear it via the FolderSelector's Change button without the
  // effect snapping it back.
  const hasPrefilledFolderRef = useRef(false);
  useEffect(() => {
    if (!run) return;
    const shouldPrefillFolder =
      !hasPrefilledFolderRef.current &&
      !!run.queue_entry?.folder_path;
    if (shouldPrefillFolder) {
      hasPrefilledFolderRef.current = true;
    }
    form.reset({
      folder_path: shouldPrefillFolder
        ? (run.queue_entry?.folder_path ?? "")
        : form.getValues("folder_path"),
      detection_model_id: run.project.detection_model_id,
      classification_model_id:
        run.project.classification_model_id ?? NO_CLASSIFIER,
      embedding_model_id: run.project.embedding_model_id ?? NO_EMBEDDING,
      excluded_classes: run.project.excluded_classes ?? [],
      taxa_mapping: run.project.taxa_mapping ?? null,
      country_code: run.project.country_code,
      state_code: run.project.state_code,
      detection_batch_size: run.project.detection_batch_size ?? null,
      classification_batch_size:
        run.project.classification_batch_size ?? null,
      embedding_batch_size: run.project.embedding_batch_size ?? null,
      video_fps: run.project.video_fps,
      media_filter: run.project.media_filter,
      detection_augment: run.project.detection_augment,
      detection_image_size: run.project.detection_image_size,
      classification_gate: run.project.classification_gate,
      sequence_smoothing: run.project.sequence_smoothing,
      smoothing_strength: (run.project.smoothing_strength ??
        "normal") as "mild" | "normal" | "aggressive",
      taxonomic_rollup: run.project.taxonomic_rollup,
      independence_interval: run.project.independence_interval,
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [run?.project.id]);

  // Brand-new run (no runId): seed the form from the user's last-used
  // settings instead of bare defaults. Fires once on mount. We keep
  // any saved model ids verbatim even if the model is no longer
  // installed — the model-status badges + the warning banner below
  // surface that rather than silently swapping the choice. Resume
  // (runId set) is handled by the effect above and must not be
  // overridden here.
  const hasRestoredRef = useRef(false);
  useEffect(() => {
    if (runId || hasRestoredRef.current) return;
    hasRestoredRef.current = true;
    const saved = loadLastUsedSettings();
    // A `?path=` query (set by the desktop --timelapse launcher) pre-fills
    // the folder for a brand-new run; it wins over the empty default.
    const queryFolder = readQueryFolder();
    if (saved || queryFolder) {
      form.reset({
        ...form.getValues(),
        ...(saved ?? {}),
        folder_path: queryFolder,
      });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runId]);

  // Brand-new run: square the restored models with the user's data type
  // once the model lists are in (the type of a model is in the catalog).
  // Declared after the restore effect so it runs after it. A resumed run
  // is left alone: it shows its own type, read from its detector.
  const hasAppliedDataTypeRef = useRef(false);
  useEffect(() => {
    if (runId || hasAppliedDataTypeRef.current) return;
    if (detectionModelsLoading || classificationModelsLoading) return;
    hasAppliedDataTypeRef.current = true;
    fitFormToDataType(getDataType(), form, {
      detectors: detectionModels,
      classifiers: classificationModels,
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runId, detectionModelsLoading, classificationModelsLoading]);

  const folderPath = form.watch("folder_path") || null;
  const detectionModelId = form.watch("detection_model_id");
  const classificationModelId = form.watch("classification_model_id");
  const labelCaption = useLabelSelectionCaption(
    classificationModelId && classificationModelId !== "none" ? classificationModelId : "",
  );
  const embeddingModelId = form.watch("embedding_model_id");
  const excludedClasses = form.watch("excluded_classes") ?? [];
  const hasClassifier =
    !!classificationModelId && classificationModelId !== NO_CLASSIFIER;
  const hasEmbedding =
    !!embeddingModelId && embeddingModelId !== NO_EMBEDDING;

  // Which advanced settings differ from their factory default. Settings are
  // sticky across runs by design (lib/folderRunSettings: run 2 starts
  // identical to run 1), so a value changed once for a test quietly governs
  // every later run. The count is badged on the collapsed section header,
  // because "Restore defaults" alone sits inside the section: the one place
  // you cannot see it without already suspecting something.
  const changedAdvanced = advancedNonDefaultKeys(form.watch());
  const advancedNonDefault = changedAdvanced.length > 0;

  // Folder scan + previous-run lookup. The lookup only fires after a
  // valid scan so we don't probe folders the user is mid-typing or
  // ones that turned out to be empty.
  const { data: scanResult, isLoading: isScanning } = useFolderScan(folderPath);
  // Per-folder choice, so local state rather than the settings form:
  // everything in that form is project-scoped and sticky across runs,
  // which is the wrong shape for "these particular files have no dates".
  const [fileMtimeChecked, setFileMtimeChecked] = useState(false);
  // Only send it while the scan still reports no capture dates, in case
  // a refetch turns some up after the box was ticked.
  const useFileMtimeFallback = Boolean(
    fileMtimeChecked && scanResult?.missing_datetime,
  );
  // Camera clock correction from the Adjust dates modal, per folder
  // like the mtime opt-in. Applied to every capture timestamp at
  // ingest via the queue entry, same as the deployment-queue flow.
  const [datetimeOffsetSeconds, setDatetimeOffsetSeconds] = useState(0);
  const [offsetModalOpen, setOffsetModalOpen] = useState(false);
  const lookupReady =
    !!folderPath && !!scanResult && scanResult.total_count > 0;
  // The live counts ride along so the lookup can tell how much of the
  // folder an interrupted run finished detecting.
  const { data: lookupRun, isFetching: isLookingUp } = useQuery({
    queryKey: [
      "folder-run-lookup",
      folderPath,
      scanResult?.image_count,
      scanResult?.video_count,
    ],
    queryFn: () => folderRunsApi.lookup(folderPath!, scanResult),
    enabled: lookupReady,
    staleTime: 30_000,
  });
  // A folder with a run already is that run: open it, whether a
  // brand-new run landed on it or the folder of an open run was changed
  // to it. Its own setup step knows whether it finished, failed or can
  // continue where it stopped, so every entry path (this page and Show
  // recent runs) shows one and the same notice and dialog. Staying here
  // used to delete that run on Start analysis, without a confirm.
  // Always a replace: this page stays mounted across the move and keeps
  // the picked folder, so a history entry for the run it was picked in
  // would redirect again on Back.
  const lookupIsOtherRun = !!lookupRun && lookupRun.id !== runId;
  useEffect(() => {
    if (!lookupRun || isLookingUp || !lookupIsOtherRun) return;
    navigate(`/folder-runs/${lookupRun.id}/setup`, { replace: true });
  }, [runId, lookupRun, isLookingUp, lookupIsOtherRun, navigate]);
  // Recent runs: the caption link only appears when there is no folder
  // picked yet AND there is at least one previous run, so it never links to
  // an empty list. The dialog owns the resume / delete behaviour.
  const [recentRunsOpen, setRecentRunsOpen] = useState(false);
  const { data: recentRuns = [] } = useQuery({
    queryKey: ["folder-runs"],
    queryFn: folderRunsApi.list,
  });

  // Dialog visibility for the destructive Re-run / discard flow.
  const [rerunOpen, setRerunOpen] = useState(false);
  // Set when a start / re-run finds nothing pending to process, so we
  // surface it instead of silently fast-forwarding to Edit.
  const [nothingToRun, setNothingToRun] = useState(false);

  const detectionModel = detectionModels.find(
    (m) => m.model_id === detectionModelId,
  );
  const classificationModel = classificationModels.find(
    (m) => m.model_id === classificationModelId,
  );
  // The run's own detector decides, so a resumed run of the other type
  // still shows its own models; the preference only stands in for a new
  // run whose detector is not loaded yet.
  const storedDataType = useDataType();
  const dataType = dataTypeOf(detectionModel) ?? storedDataType;
  const detectorsForType = modelsForDataType(detectionModels, dataType);
  const classifiersForType = modelsForDataType(classificationModels, dataType);
  // Where the species model's boxes come from decides which rows apply
  // (lib/box-source.ts): without a separate detector the detector row
  // shows a notice, and for a full-image model the detection settings
  // are greyed out.
  const boxSource = boxesFrom(classificationModel);
  const fullImageCls = boxSource === "full_image";
  const noDetectorModel = modelWithoutDetector(classificationModel);
  const embeddingModel = embeddingModels.find(
    (m) => m.model_id === embeddingModelId,
  );

  const { data: detectionStatus, isLoading: detStatusLoading } = useQuery({
    queryKey: ["model-status", detectionModelId],
    queryFn: () => modelsApi.getModelStatus(detectionModelId),
    enabled: !!detectionModelId,
  });
  const { data: classificationStatus, isLoading: clsStatusLoading } =
    useQuery({
      queryKey: ["model-status", classificationModelId],
      queryFn: () => modelsApi.getModelStatus(classificationModelId!),
      enabled: hasClassifier,
    });
  const { data: embeddingStatus, isLoading: embStatusLoading } = useQuery({
    queryKey: ["model-status", embeddingModelId],
    queryFn: () => modelsApi.getModelStatus(embeddingModelId!),
    enabled: hasEmbedding,
  });
  // True while any relevant status query is still on its first load
  // for the current model id. Used to hold back the "needs setup"
  // warning so it doesn't flash when the user switches models (the
  // new id's status is briefly unknown).
  const statusLoading =
    detStatusLoading ||
    (hasClassifier && clsStatusLoading) ||
    (hasEmbedding && embStatusLoading);

  const { data: taxonomy } = useQuery({
    queryKey: ["taxonomy", classificationModelId],
    queryFn: () => modelsApi.getTaxonomy(classificationModelId!),
    enabled: hasClassifier,
  });

  // Same query (and cache entry) as LabelSelectionField uses internally.
  // Needed here to know whether the selected classifier is geofenced,
  // which makes the country choice a required field on submit.
  const { data: clsGeofence } = useQuery({
    queryKey: ["model-geofence", classificationModelId],
    queryFn: () => modelsApi.getModelGeofence(classificationModelId!),
    enabled: hasClassifier,
    staleTime: Infinity,
  });
  const requiresCountryChoice =
    hasClassifier && !!clsGeofence?.has_geofence && !!clsGeofence?.countries;

  const prepProgress = useTaskProgress({
    taskId: preparingTaskId,
    onComplete: () => {
      invalidateModelMetadata(queryClient, preparingModelId);
      setPreparingTaskId(null);
      setPreparingModelId(null);
      setPrepStage("form");
    },
    onError: (msg, kind) => {
      setPreparationError(msg);
      setPreparationErrorKind(kind);
      setPrepStage("error");
      setPreparingTaskId(null);
    },
    onCancelled: () => {
      setPreparingTaskId(null);
      setPreparingModelId(null);
      setPrepStage("form");
    },
  });

  const { prepare: startPrepare, agplDialog } = useModelPrepare({
    onStarted: (modelId, taskId) => {
      setPreparingModelId(modelId);
      setPreparingTaskId(taskId);
      setPrepStage("preparing");
    },
    onError: (modelId, message) => {
      setPreparingModelId(modelId);
      setPreparationError(message);
      // The request never reached a build, so there is no kind. Always
      // set alongside the message, so a kind cannot outlive it.
      setPreparationErrorKind(undefined);
      setPrepStage("error");
    },
  });
  const cancelPrepare = () => {
    // Real cancel over the WebSocket; the worker kills its subprocess and
    // replies "cancelled" (handled by onCancelled). Falls back to detaching
    // if no task is live so the modal can't get stuck.
    if (preparingTaskId) {
      prepProgress.cancel();
    } else {
      setPreparingModelId(null);
      setPrepStage("form");
    }
  };
  const retryPrepare = () => {
    if (preparingModelId) {
      setPreparationError(null);
      startPrepare(preparingModelId);
    }
  };

  /** Shared "push the form fields onto the project row" helper. */
  const persistSettings = (projectId: string, data: SettingsFormData) =>
    projectsApi.update(projectId, {
      detection_model_id: data.detection_model_id,
      classification_model_id:
        data.classification_model_id === NO_CLASSIFIER
          ? null
          : data.classification_model_id,
      embedding_model_id:
        data.embedding_model_id === NO_EMBEDDING
          ? null
          : data.embedding_model_id,
      excluded_classes: data.excluded_classes,
      taxa_mapping:
        data.classification_model_id === NO_CLASSIFIER
          ? null
          : (data.taxa_mapping ?? null),
      // ALL is a form-only sentinel ("user explicitly chose all
      // labels"); the API and DB know only real ISO codes or null.
      country_code: toApiCountryCode(data.country_code),
      state_code: data.state_code,
      detection_batch_size: data.detection_batch_size,
      classification_batch_size: data.classification_batch_size,
      embedding_batch_size: data.embedding_batch_size,
      video_fps: data.video_fps,
      media_filter: data.media_filter,
      detection_augment: data.detection_augment,
      detection_image_size: data.detection_image_size,
      classification_gate: data.classification_gate,
      // counting_threshold is left at its created default
      // (DEFAULT_COUNTING_THRESHOLD) — the one in-app floor, decoupled
      // from the gate, so the grid, counts, and verification pills all
      // agree. The gate is a separate inference knob.
      sequence_smoothing: data.sequence_smoothing,
      smoothing_strength: data.smoothing_strength,
      taxonomic_rollup: data.taxonomic_rollup,
      independence_interval: data.independence_interval,
    });

  /** Start analysis in an existing run. PATCH settings, kick the
   * deployment queue, and either pop the RunQueueModal or skip
   * straight to verification if the queue had nothing pending. */
  const startAnalysis = useMutation({
    mutationFn: async (data: SettingsFormData) => {
      if (!runId) throw new Error("missing run id");
      await persistSettings(runId, data);
      const resp = await deploymentQueueApi.process({ project_id: runId });
      return resp;
    },
    onSuccess: (resp) => {
      // The save above may have given the run inherited hotkey slots.
      // mutationFn throws without a run id, so it is set here.
      queryClient.invalidateQueries({
        queryKey: projectQueryOptions(runId!).queryKey,
      });
      if (resp.jobs_started === 0 || resp.job_ids.length === 0) {
        // Nothing pending to process (e.g. the queue entry was already
        // consumed or is in a non-pending state). Surface it rather
        // than silently jumping to Edit with stale results.
        setNothingToRun(true);
        return;
      }
      setRunState({
        jobIds: resp.job_ids,
        queueEntryIds: resp.queue_entry_ids,
      });
    },
  });

  /** Create a brand-new folder run. Used when there's no `runId` in
   * the URL (the `/folder-runs/new` path) and when the user changed
   * the folder of an existing run to one without a run (a folder that
   * has a run opens that run, see the lookup redirect). After create
   * the page reroutes to the new run's `/model` URL and starts
   * analysis there. */
  const createRun = useMutation({
    mutationFn: async ({
      data,
      payload,
    }: {
      data: SettingsFormData;
      payload: FolderRunCreate;
    }) => {
      const created = await folderRunsApi.create(payload);
      // create() returns the project at its default settings, before
      // persistSettings saves the chosen models. Merge the updated
      // project back in so the run we cache in onSuccess hydrates the
      // form with the real selections, not empty defaults. Without this,
      // closing the run modal reveals an empty model step until reload.
      const project = await persistSettings(created.project.id, data);
      const run = { ...created, project };
      const resp = await deploymentQueueApi.process({
        project_id: created.project.id,
      });
      return { run, resp };
    },
    onSuccess: ({ run, resp }) => {
      queryClient.setQueryData(["folder-run", run.project.id], run);
      queryClient.invalidateQueries({
        queryKey: ["folder-run-lookup", run.queue_entry?.folder_path],
      });
      if (resp.jobs_started === 0 || resp.job_ids.length === 0) {
        navigate(`/folder-runs/${run.project.id}/labels`);
        return;
      }
      navigate(`/folder-runs/${run.project.id}/setup`);
      setRunState({
        jobIds: resp.job_ids,
        queueEntryIds: resp.queue_entry_ids,
      });
    },
  });

  /** Wipe the existing analysis output and re-process under the
   * current settings. Destructive: detections + verifications are
   * deleted by `POST /api/folder-runs/{id}/rerun`. The confirm
   * dialog gates this mutation. */
  const rerunAnalysis = useMutation({
    mutationFn: async ({
      data,
      keepCheckpoint,
    }: {
      data: SettingsFormData;
      keepCheckpoint: boolean;
    }) => {
      if (!runId) throw new Error("missing run id");
      await persistSettings(runId, data);
      const reset = await folderRunsApi.rerun(runId, {
        keep_checkpoint: keepCheckpoint,
      });
      queryClient.setQueryData(["folder-run", runId], reset);
      const resp = await deploymentQueueApi.process({ project_id: runId });
      return resp;
    },
    onSuccess: (resp) => {
      // The save above may have given the run inherited hotkey slots.
      // mutationFn throws without a run id, so it is set here.
      queryClient.invalidateQueries({
        queryKey: projectQueryOptions(runId!).queryKey,
      });
      if (resp.jobs_started === 0 || resp.job_ids.length === 0) {
        setNothingToRun(true);
        return;
      }
      setRunState({
        jobIds: resp.job_ids,
        queueEntryIds: resp.queue_entry_ids,
      });
    },
  });

  const skipAnalysis = () => {
    if (!lookupRun) return;
    // Go to the furthest step the run reached, so skipping the re-run
    // never drags the user backward (e.g. from an already-reached save
    // step down to labels). A run that never advanced past setup falls
    // forward to labels, the first post-analysis step.
    const target = lookupRun.step === "setup" ? "labels" : lookupRun.step;
    navigate(`/folder-runs/${lookupRun.id}/${target}`);
  };

  /** Remember the committed settings (everything but the folder path)
   * so the next brand-new run seeds from them. Called on every commit
   * path: start, create-new, re-run. */
  const persistLastUsed = (data: SettingsFormData) => {
    saveLastUsedSettings({
      detection_model_id: data.detection_model_id,
      classification_model_id: data.classification_model_id,
      embedding_model_id: data.embedding_model_id,
      excluded_classes: data.excluded_classes,
      country_code: data.country_code,
      state_code: data.state_code,
      detection_batch_size: data.detection_batch_size,
      classification_batch_size: data.classification_batch_size,
      embedding_batch_size: data.embedding_batch_size,
      video_fps: data.video_fps,
      media_filter: data.media_filter,
      detection_augment: data.detection_augment,
      detection_image_size: data.detection_image_size,
      classification_gate: data.classification_gate,
      // counting_threshold is left at its created default
      // (DEFAULT_COUNTING_THRESHOLD) — the one in-app floor, decoupled
      // from the gate, so the grid, counts, and verification pills all
      // agree. The gate is a separate inference knob.
      sequence_smoothing: data.sequence_smoothing,
      smoothing_strength: data.smoothing_strength,
      taxonomic_rollup: data.taxonomic_rollup,
      independence_interval: data.independence_interval,
    });
  };

  /** The dialog deliberately stays open until the mutation settles. Wiping
   * a large run's rows is not instant, and the dialog is the only thing on
   * screen that can say so: the notice row behind it merely greys out its
   * buttons. Closing on settle rather than on success preserves today's
   * error behaviour, where the message renders on the page underneath. */
  const confirmRerun = (keepCheckpoint: boolean) => {
    setNothingToRun(false);
    const closeDialog = () => setRerunOpen(false);
    const data = form.getValues();
    persistLastUsed(data);
    // Always the open run: the dialog only opens from its own notice or
    // its own Start button, and it resets through the dedicated endpoint.
    rerunAnalysis.mutate({ data, keepCheckpoint }, { onSettled: closeDialog });
  };

  /** Submit dispatcher. The button label / action depend on the run
   * state — see `actionMode` below for the full matrix. */
  const onSubmit = (data: SettingsFormData) => {
    if (!folderPath || !scanResult) return;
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
    const currentFolder = run?.queue_entry?.folder_path;
    const folderChanged = !!runId && currentFolder !== folderPath;

    setNothingToRun(false);
    persistLastUsed(data);

    if (!runId || folderChanged) {
      createRun.mutate({
        data,
        payload: {
          source_folder: folderPath,
          image_count: scanResult.image_count,
          video_count: scanResult.video_count,
          use_file_mtime_fallback: useFileMtimeFallback,
          datetime_offset_seconds: datetimeOffsetSeconds || null,
        },
      });
      return;
    }
    if (isTerminal) {
      setRerunOpen(true);
      return;
    }
    startAnalysis.mutate(data);
  };

  // /folder-runs/new mounts this page with no runId. The Setup page
  // handles that case end-to-end (no project yet, no queue entry, no
  // run cache). Only show the loading card when we have a runId but
  // the run hasn't loaded yet.
  // Hold the form until the model lists are in. The pickers are
  // controlled Selects seeded from the run's project row (existing run)
  // or last-used settings (brand-new run). If a model id is assigned
  // before its <SelectItem> is mounted, Radix can't match the value and
  // falls back to the placeholder, leaving the classifier (and the
  // detection / embedding pickers) blank on a cold load / hard refresh.
  const modelListsLoading =
    detectionModelsLoading ||
    classificationModelsLoading ||
    embeddingModelsLoading;
  if ((runId && (isLoading || !run)) || modelListsLoading) {
    return (
      <Card>
        <CardContent className="py-12 text-center text-sm text-muted-foreground">
          {t("common.loading", "Loading...")}
        </CardContent>
      </Card>
    );
  }

  // A detector that no analysis will run does not have to be set up.
  const detReady = !!noDetectorModel || detectionStatus?.status === "ready";
  const clsReady = !hasClassifier || classificationStatus?.status === "ready";
  const embReady = !hasEmbedding || embeddingStatus?.status === "ready";
  // Every selected model installed + ready. Gates both Start and
  // Re-run, and drives the "needs setup" warning. Important for the
  // restored-settings case: a remembered model may no longer be
  // installed, and we never silently swap it.
  const modelsReady = detReady && clsReady && embReady;
  // Missing capture dates no longer block a run: the backend ingests
  // date-less files (they just drop out of time-based stats), and the
  // scan surfaces a non-blocking note. So `folderReady` only needs
  // files present.
  const folderReady =
    !!folderPath &&
    !isScanning &&
    !!scanResult &&
    scanResult.total_count > 0;
  const queueStatus = run?.queue_entry?.status;
  const isTerminal =
    queueStatus === "completed" || queueStatus === "failed";
  // Continue is only honest while the form still holds the detection
  // settings the journals were made under: the lookup is keyed by folder
  // and not refetched on form edits, and a re-run persists the form first,
  // so a changed image size would make the worker start them over.
  const canContinue =
    !!lookupRun?.detection_resume &&
    form.watch("detection_model_id") === lookupRun.detection_model_id &&
    form.watch("detection_image_size") === lookupRun.detection_image_size &&
    form.watch("detection_augment") === lookupRun.detection_augment &&
    // The frame rate only decides the videos' work.
    (!scanResult?.video_count || form.watch("video_fps") === lookupRun.video_fps);
  const isMutating =
    startAnalysis.isPending ||
    createRun.isPending ||
    rerunAnalysis.isPending;
  // The notice row (Skip / Re-run) is for the open run only, once it
  // finished or failed: a folder with another run redirects to that run
  // (see the lookup above), which then shows its own notice. Terminal
  // state is required, otherwise mid-analysis chip back-nav would hide
  // the Start button users need to kick the analysis off.
  const lookupIsCurrent = !!lookupRun && lookupRun.id === runId;
  const showCompletedNotice = lookupIsCurrent && isTerminal;

  const canStart =
    modelsReady &&
    folderReady &&
    !isLookingUp &&
    // About to redirect to that run; never start from here.
    !lookupIsOtherRun &&
    !showCompletedNotice &&
    !isMutating;

  const prepModel =
    preparingModelId === detectionModelId
      ? detectionModel
      : preparingModelId === classificationModelId
        ? classificationModel
        : embeddingModel;

  return (
    <>
      <StepHeader
        title={t("folderRun.setup.title", "Set up the analysis")}
        caption={t("folderRun.setup.help", "Pick the folder and AI models. Adjust settings if needed.")}
      />
      <Card>
        <CardContent className="space-y-6 p-6">
          <Form {...form}>
            <form onSubmit={form.handleSubmit(onSubmit)}>
              <TooltipProvider>
                {/* Folder row + model rows share one form-slot so the
                    form's space-y-6 doesn't insert an extra gap on top
                    of the divider between them. */}
                <div>
                <div className="space-y-0">
                  <FormField
                    control={form.control}
                    name="folder_path"
                    render={({ field }) => (
                      <div className="grid grid-cols-2 items-center gap-8 pb-6 border-b">
                        <div className="space-y-1">
                          <FormLabel>{t("folderRun.folder.label", "Folder")}</FormLabel>
                          <FormDescription className="text-sm">
                            {SETTING_CAPTIONS.folder}
                          </FormDescription>
                        </div>
                        <div className="space-y-2">
                          {/* space-y-1 puts the link 4px under the field, the
                              same slot (and style) the scan caption's "Adjust
                              dates" link uses once a folder is picked. Only
                              one of the two is ever visible. */}
                          <div className="space-y-1">
                            <FormControl>
                              <FolderSelector
                                variant="source"
                                value={field.value || null}
                                onChange={(v) => {
                                  field.onChange(v ?? "");
                                  setFileMtimeChecked(false);
                                  setDatetimeOffsetSeconds(0); // per-folder correction
                                }}
                                hideLabel
                                compactScanResult
                                missingDateNote={t("folderRun.folder.missingDates", "AddaxAI will still detect and classify these files, but the date column in your results will be empty.")}
                                useFileMtimeFallback={useFileMtimeFallback}
                                onUseFileMtimeFallbackChange={setFileMtimeChecked}
                                datetimeOffsetSeconds={datetimeOffsetSeconds}
                                onAdjustDates={() => setOffsetModalOpen(true)}
                              />
                            </FormControl>
                            {/* Re-entry shortcut: a folder run persists its
                                step, but the only way back into one is
                                re-finding its folder. Offered only while no
                                folder is picked (so it never competes with the
                                configure-a-run flow) and only when there is
                                something to show. */}
                            {!field.value && recentRuns.length > 0 && (
                              <p className="pl-3 text-xs">
                                <button
                                  type="button"
                                  onClick={() => setRecentRunsOpen(true)}
                                  className="font-medium text-primary hover:underline"
                                >
                                  {t("folderRun.recent.show", "Show recent runs")}
                                </button>
                              </p>
                            )}
                          </div>
                          <FormMessage />
                        </div>
                      </div>
                    )}
                  />
                </div>

                {/* Hide the model + advanced config until a folder is
                    picked, so the only task on first view is "select a
                    folder". It reappears once a folder is chosen. */}
                <div className={folderPath ? undefined : "hidden"}>
                <div className="space-y-0 divide-y border-b">
                  <FormField
                    control={form.control}
                    name="detection_model_id"
                    render={({ field }) => (
                      <SettingRow
                        label={t("folderRun.detector.label", "Detection model")}
                        description={SETTING_CAPTIONS.detectionModel}
                      >
                        {noDetectorModel ? (
                          <NoDetectorNotice model={noDetectorModel} />
                        ) : (
                          <>
                            <ModelSelect
                              value={field.value}
                              onValueChange={field.onChange}
                              models={detectionModels}
                              placeholder={t("folderRun.detector.select", "Select detection model")}
                              onShowInfo={() => setShowDetInfo(true)}
                            >
                              {detectorsForType.map((m) => (
                                <ModelSelectItem key={m.model_id} model={m} />
                              ))}
                            </ModelSelect>
                            {detectionStatus &&
                              detectionStatus.status !== "ready" && (
                                <ModelStatusBadge
                                  status={detectionStatus}
                                  onPrepare={() => startPrepare(detectionModelId)}
                                  isPreparing={false}
                                />
                              )}
                            <FormMessage />
                          </>
                        )}
                      </SettingRow>
                    )}
                  />

                  <FormField
                    control={form.control}
                    name="classification_model_id"
                    render={({ field }) => (
                      <div className="grid grid-cols-2 items-center gap-8 py-6">
                        <div className="space-y-1">
                          <FormLabel>{t("folderRun.classifier.label", "Classification model")}</FormLabel>
                          <FormDescription className="text-sm">
                            {SETTING_CAPTIONS.classificationModel}
                          </FormDescription>
                        </div>
                        <div className="space-y-2">
                          {/* A data type with no classifier gets the notice
                              alone: a picker holding only "none" asks a
                              question with one answer. */}
                          {classifiersForType.length === 0 ? (
                            <NoClassifierNotice noneAvailable />
                          ) : (
                            <>
                              <ModelSelect
                                value={field.value ?? NO_CLASSIFIER}
                                onValueChange={(val) => {
                                  if (val !== field.value) {
                                    clearSpeciesSelection(form.setValue);
                                  }
                                  field.onChange(val);
                                }}
                                models={classificationModels}
                                placeholder={t("folderRun.classifier.select", "Select classification model")}
                                noneValue={NO_CLASSIFIER}
                                noneLabel={t("folderRun.classifier.none", "No classification model")}
                                onShowInfo={() => setShowClsInfo(true)}
                              >
                                <SelectItem value={NO_CLASSIFIER}>
                                  ∅ {t("folderRun.classifier.none", "No classification model")}
                                  <br />
                                  <span className="text-xs text-muted-foreground">
                                    {t("folderRun.classifier.noneHelp", "Run animal detector only, identify species manually")}
                                  </span>
                                </SelectItem>
                                <ClassificationModelGroupedItems
                                  models={classifiersForType}
                                />
                              </ModelSelect>
                              {hasClassifier &&
                                classificationStatus &&
                                classificationStatus.status !== "ready" && (
                                  <ModelStatusBadge
                                    status={classificationStatus}
                                    onPrepare={() =>
                                      startPrepare(classificationModelId!)
                                    }
                                    isPreparing={false}
                                  />
                                )}
                              {!hasClassifier && <NoClassifierNotice />}
                            </>
                          )}
                          <FormMessage />
                        </div>
                      </div>
                    )}
                  />

                  {hasClassifier && taxonomy && (
                    <div className="grid grid-cols-2 items-center gap-8 py-6">
                      <div className="space-y-1">
                        <FormLabel>{t("folderRun.species.label", "Species selection")}</FormLabel>
                        <FormDescription className="text-sm">
                          {labelCaption}
                        </FormDescription>
                      </div>
                      <div>
                        <LabelSelectionField
                          modelId={classificationModelId!}
                          excludedClasses={excludedClasses}
                          allClasses={taxonomy.all_classes ?? []}
                          countryCode={form.watch("country_code")}
                          stateCode={form.watch("state_code")}
                          onExclusionChange={(classes) =>
                            form.setValue("excluded_classes", classes, {
                              shouldDirty: true,
                            })
                          }
                          onLocationChange={(country, state) => {
                            form.clearErrors("country_code");
                            form.setValue("country_code", country, {
                              shouldDirty: true,
                            });
                            form.setValue("state_code", state, { shouldDirty: true });
                          }}
                          taxaMapping={form.watch("taxa_mapping")}
                          onTaxaMappingChange={(mapping) => {
                            form.clearErrors("country_code");
                            form.setValue("taxa_mapping", mapping, {
                              shouldDirty: true,
                            });
                          }}
                          error={
                            form.formState.errors.country_code?.message
                          }
                        />
                      </div>
                    </div>
                  )}
                </div>

                <Collapsible
                  open={advancedOpen}
                  onOpenChange={setAdvancedOpen}
                >
                  <CollapsibleTrigger asChild>
                    <button
                      type="button"
                      className="flex items-center gap-2 py-4 text-left text-sm font-semibold leading-none transition-colors hover:text-primary"
                    >
                      <span>{t("folderRun.setup.advanced", "Advanced settings")}</span>
                      <ChevronDown
                        className={`h-4 w-4 transition-transform ${
                          advancedOpen ? "rotate-180" : ""
                        }`}
                      />
                      {/* Visible while collapsed: this is the only warning
                          that a setting carried over from a previous run.
                          "custom" is the word the fields inside already use
                          for a non-default value (BatchSizeRow, ImageSizeRow
                          both offer Default / Custom), and unlike "changed"
                          it doesn't imply the user did it just now. */}
                      {advancedNonDefault && (
                        <Badge variant="secondary" className="font-normal">
                          {t("folderRun.advanced.custom", {
                            count: changedAdvanced.length,
                            defaultValue_one: "{{count}} custom setting",
                            defaultValue_other: "{{count}} custom settings",
                          })}
                        </Badge>
                      )}
                    </button>
                  </CollapsibleTrigger>
                  {/* Bracket the advanced fields with border-y to match
                      the basic models section above. The toggle sits
                      centered between that section's bottom rule and this
                      top rule (its py-4 gives equal space to each). */}
                  <CollapsibleContent className="space-y-0 divide-y border-y mb-4">
                    <FormField
                      control={form.control}
                      name="embedding_model_id"
                      render={({ field }) => (
                        // No isCustom: the model choice is a deliberate
                        // selection, not a tuning default (see
                        // ADVANCED_SETTINGS_DEFAULTS, which excludes it).
                        <SettingRow
                          label={t("folderRun.embedding.label", "Embedding model")}
                          description={SETTING_CAPTIONS.embeddingModel}
                        >
                            <ModelSelect
                              value={field.value ?? NO_EMBEDDING}
                              onValueChange={(val) =>
                                field.onChange(
                                  val === NO_EMBEDDING ? NO_EMBEDDING : val,
                                )
                              }
                              models={embeddingModels}
                              placeholder={t("folderRun.embedding.select", "Select embedding model")}
                              noneValue={NO_EMBEDDING}
                              noneLabel={t("folderRun.embedding.none", "No embedding model")}
                              onShowInfo={() => setShowEmbInfo(true)}
                            >
                              <SelectItem value={NO_EMBEDDING}>
                                ∅ {t("folderRun.embedding.none", "No embedding model")}
                                <br />
                                <span className="text-xs text-muted-foreground">
                                  {t("folderRun.embedding.noneHelp", "Skip if you don't need similarity sort or clustering")}
                                </span>
                              </SelectItem>
                              {embeddingModels
                                .filter((m) => m.model_id !== "none")
                                .map((m) => (
                                  <ModelSelectItem key={m.model_id} model={m} />
                                ))}
                            </ModelSelect>
                            {hasEmbedding &&
                              embeddingStatus &&
                              embeddingStatus.status !== "ready" && (
                                <ModelStatusBadge
                                  status={embeddingStatus}
                                  onPrepare={() =>
                                    startPrepare(embeddingModelId!)
                                  }
                                  isPreparing={false}
                                />
                              )}
                            <FormMessage />
                        </SettingRow>
                      )}
                    />

                    {/* Sits above Video frame rate: it decides whether
                        videos are read at all, which the frame rate then
                        only matters for. */}
                    <FormField
                      control={form.control}
                      name="media_filter"
                      render={({ field }) => (
                        <SettingRow
                          label={t("folderRun.advanced.media", "Media to analyse")}
                          isCustom={changedAdvanced.includes("media_filter")}
                          description={SETTING_CAPTIONS.mediaFilter}
                        >
                          <Select
                            value={field.value}
                            onValueChange={field.onChange}
                          >
                            <FormControl>
                              <SelectTrigger>
                                <SelectValue />
                              </SelectTrigger>
                            </FormControl>
                            <SelectContent>
                              {MEDIA_FILTER_OPTIONS.map((opt) => (
                                <SelectItem key={opt.value} value={opt.value}>
                                  {opt.label}
                                </SelectItem>
                              ))}
                            </SelectContent>
                          </Select>
                          <FormMessage />
                        </SettingRow>
                      )}
                    />

                    <FormField
                      control={form.control}
                      name="video_fps"
                      render={({ field }) => (
                        <SettingRow
                          label={t("folderRun.advanced.frameRate", "Video frame rate")}
                          isCustom={changedAdvanced.includes("video_fps")}
                          description={SETTING_CAPTIONS.videoFrameRate}
                        >
                          <Select
                            key={String(field.value)}
                            value={String(field.value)}
                            onValueChange={(v) =>
                              field.onChange(parseFloat(v))
                            }
                          >
                            <FormControl>
                              <SelectTrigger>
                                <SelectValue />
                              </SelectTrigger>
                            </FormControl>
                            <SelectContent>
                              {VIDEO_FPS_OPTIONS.map((opt) => (
                                <SelectItem
                                  key={opt.value}
                                  value={opt.value}
                                >
                                  {opt.label}
                                </SelectItem>
                              ))}
                            </SelectContent>
                          </Select>
                          <FormMessage />
                        </SettingRow>
                      )}
                    />

                    <ImageSizeRow
                      control={form.control}
                      name="detection_image_size"
                      label={t("folderRun.advanced.imageSize", "Detection image size")}
                      disabled={fullImageCls}
                      description={
                        fullImageCls
                          ? SETTING_CAPTIONS.fullImageClassifier
                          : SETTING_CAPTIONS.detectionImageSize
                      }
                    />

                    <FormField
                      control={form.control}
                      name="detection_augment"
                      render={({ field }) => (
                        <SettingRow
                          label={t("folderRun.advanced.augmentation", "Image augmentation")}
                          isCustom={changedAdvanced.includes("detection_augment")}
                          disabled={fullImageCls}
                          description={
                            fullImageCls
                              ? SETTING_CAPTIONS.fullImageClassifier
                              : SETTING_CAPTIONS.imageAugmentation
                          }
                        >
                          <Switch
                            checked={field.value}
                            onCheckedChange={field.onChange}
                          />
                          <FormMessage />
                        </SettingRow>
                      )}
                    />

                    {/* The gate decides which boxes are classified and
                        which are embedded, so it only does nothing when
                        neither model is chosen. */}
                    {(hasClassifier || hasEmbedding) && (
                    <FormField
                      control={form.control}
                      name="classification_gate"
                      render={({ field }) => (
                        <SettingRow
                          label={t("folderRun.advanced.gate", "Classify detections above")}
                          isCustom={changedAdvanced.includes("classification_gate")}
                          disabled={fullImageCls}
                          description={
                            fullImageCls
                              ? SETTING_CAPTIONS.fullImageClassifier
                              : SETTING_CAPTIONS.classificationGate
                          }
                        >
                          <ConfidenceSlider
                            value={field.value}
                            onChange={(vals) => field.onChange(vals[0])}
                            valueLabel={
                              <span className="min-w-[3.5rem] shrink-0 text-right text-sm font-medium">
                                {formatConfidencePct(field.value)}
                              </span>
                            }
                          />
                          <FormMessage />
                        </SettingRow>
                      )}
                    />
                    )}

                    {/* Batch sizes last: pure performance knobs that most
                        users should not touch (see their captions). */}
                    {detectionModel && (
                      <BatchSizeRow
                        control={form.control}
                        name="detection_batch_size"
                        label={t("folderRun.advanced.detectionBatch", "Detection batch size")}
                        disabled={fullImageCls}
                        description={
                          fullImageCls
                            ? SETTING_CAPTIONS.fullImageClassifier
                            : SETTING_CAPTIONS.detectionBatchSize
                        }
                        defaultGpu={detectionModel.default_batch_size_gpu}
                        defaultCpu={detectionModel.default_batch_size_cpu}
                      />
                    )}

                    {hasClassifier && classificationModel && (
                      <BatchSizeRow
                        control={form.control}
                        name="classification_batch_size"
                        label={t("folderRun.advanced.classificationBatch", "Classification batch size")}
                        disabled={boxSource === "self"}
                        description={
                          boxSource === "self"
                            ? SETTING_CAPTIONS.selfDetectingBatchSize
                            : SETTING_CAPTIONS.classificationBatchSize
                        }
                        defaultGpu={
                          classificationModel.default_batch_size_gpu
                        }
                        defaultCpu={
                          classificationModel.default_batch_size_cpu
                        }
                      />
                    )}

                    {hasEmbedding && embeddingModel && (
                      <BatchSizeRow
                        control={form.control}
                        name="embedding_batch_size"
                        label={t("folderRun.advanced.embeddingBatch", "Embedding batch size")}
                        description={SETTING_CAPTIONS.embeddingBatchSize}
                        defaultGpu={embeddingModel.default_batch_size_gpu}
                        defaultCpu={embeddingModel.default_batch_size_cpu}
                      />
                    )}

                    {/* The retroactive analysis settings (independence
                        interval, smoothing, taxonomic rollup) have no UI
                        here: they live on the Labels step's analysis
                        panel, where their effect is visible and they can
                        be retuned with a reprocess. The form still
                        carries their values (seeded from the last run
                        via localStorage) so the initial analysis applies
                        them. */}
                    {advancedNonDefault && (
                      <div className="flex justify-end py-3">
                        <Button
                          type="button"
                          variant="outline"
                          size="sm"
                          onClick={() => restoreAdvancedDefaults(form.setValue)}
                        >
                          <RotateCcw className="mr-2 h-4 w-4" />
                          {t("folderRun.advanced.restore", "Restore defaults")}
                        </Button>
                      </div>
                    )}
                  </CollapsibleContent>
                </Collapsible>
                </div>
                </div>

                {/* Action area floats below the form rows (no divider —
                    the buttons are self-evidently the action). Light top
                    padding because the content above already carries its
                    own bottom padding (row py-6, or the collapsed
                    trigger py-3). */}
                <div className="space-y-3 pt-2">
                  {folderReady && !modelsReady && !statusLoading && (
                    <Callout variant="warning" size="compact">
                      {t("folderRun.start.modelsNotReady", "One or more selected models need to be set up before you can run. Check the model rows above.")}
                    </Callout>
                  )}

                  {nothingToRun && (
                    <Callout
                      variant="warning"
                      size="compact"
                      action={
                        <Button
                          type="button"
                          variant="outline"
                          size="sm"
                          onClick={() =>
                            navigate(`/folder-runs/${runId}/labels`)
                          }
                        >
                          {t("folderRun.start.viewResults", "View results")}
                        </Button>
                      }
                    >
                      {t("folderRun.start.nothingToDo", "Nothing to analyse — this folder looks already processed.")}
                    </Callout>
                  )}

                  {(startAnalysis.isError ||
                    createRun.isError ||
                    rerunAnalysis.isError) && (
                    <p className="text-sm text-destructive">
                      {(() => {
                        const err =
                          startAnalysis.error ??
                          createRun.error ??
                          rerunAnalysis.error;
                        return t("folderRun.start.failed", "Could not start analysis: {{reason}}", {
                          reason:
                            err instanceof Error
                              ? err.message
                              : t("folderRun.start.unknownReason", "unknown error"),
                        });
                      })()}
                    </p>
                  )}

                  {showCompletedNotice ? (
                    <CompletedRunNotice
                      failed={lookupIsCurrent && queueStatus === "failed"}
                      isBusy={isMutating}
                      canRerun={modelsReady}
                      onSkipAnalysis={skipAnalysis}
                      onRerun={() => setRerunOpen(true)}
                    />
                  ) : (
                    <div className="flex items-center justify-end">
                      <Tooltip>
                        <TooltipTrigger asChild>
                          <span>
                            <Button
                              type="submit"
                              disabled={!canStart}
                              className="gap-2"
                              size="lg"
                            >
                              {isMutating || isScanning ? (
                                <Loader2 className="h-4 w-4 animate-spin" />
                              ) : (
                                <Sparkles className="h-4 w-4" />
                              )}
                              {isMutating
                                ? t("folderRun.start.starting", "Starting...")
                                : isScanning
                                  ? t("folderRun.start.scanning", "Scanning folder...")
                                  : t("folderRun.start.button", "Start analysis")}
                            </Button>
                          </span>
                        </TooltipTrigger>
                        {!canStart && !isMutating && !isScanning && (
                          <TooltipContent>
                            <p>{actionTooltip(
                              folderReady,
                              !!folderPath,
                            )}</p>
                          </TooltipContent>
                        )}
                      </Tooltip>
                    </div>
                  )}
                </div>
              </TooltipProvider>
            </form>
          </Form>
        </CardContent>
      </Card>

      <ModelInfoSheet
        modelId={detectionModelId}
        open={showDetInfo}
        onOpenChange={setShowDetInfo}
      />
      <ModelInfoSheet
        modelId={hasClassifier ? classificationModelId : null}
        open={showClsInfo}
        onOpenChange={setShowClsInfo}
      />
      <ModelInfoSheet
        modelId={hasEmbedding ? embeddingModelId : null}
        open={showEmbInfo}
        onOpenChange={setShowEmbInfo}
      />

      <RecentRunsDialog
        open={recentRunsOpen}
        onOpenChange={setRecentRunsOpen}
      />

      <Dialog
        open={prepStage === "preparing" || prepStage === "error"}
        onOpenChange={(open) => {
          if (!open) {
            if (prepStage === "preparing") cancelPrepare();
            if (prepStage === "error") {
              setPreparationError(null);
              setPrepStage("form");
            }
          }
        }}
      >
        <DialogContent className="max-w-xl" nonDismissable>
          {prepStage === "preparing" && preparingModelId && (
            <ModelPreparationView
              modelName={prepModel?.friendly_name ?? preparingModelId}
              modelEmoji={prepModel?.emoji ?? "📦"}
              progress={prepProgress.progress}
              message={prepProgress.message}
              onCancel={cancelPrepare}
            />
          )}
          {prepStage === "error" && (
            <ModelPreparationErrorView
              errorMessage={preparationError ?? t("folderRun.setup.unknownError", "Unknown error")}
              errorKind={preparationErrorKind}
              onRetry={retryPrepare}
              onCancel={() => {
                setPreparationError(null);
                setPrepStage("form");
              }}
            />
          )}
        </DialogContent>
      </Dialog>

      {agplDialog}

      <RerunConfirmDialog
        open={rerunOpen}
        run={lookupRun ?? null}
        failed={lookupIsCurrent && queueStatus === "failed"}
        canContinue={canContinue}
        isBusy={rerunAnalysis.isPending || createRun.isPending}
        onCancel={() => setRerunOpen(false)}
        onConfirm={confirmRerun}
      />

      {/* Datetime offset modal (camera clock correction) */}
      {folderPath && scanResult && (
        <DatetimeOffsetModal
          open={offsetModalOpen}
          onOpenChange={setOffsetModalOpen}
          sampleFiles={scanResult.sample_files}
          folderPath={folderPath}
          currentOffsetSeconds={datetimeOffsetSeconds}
          onApply={setDatetimeOffsetSeconds}
          useFileMtimeFallback={useFileMtimeFallback}
        />
      )}

      {runState && runId && (
        <RunQueueModal
          open={runState !== null}
          onOpenChange={(open) => {
            if (!open) {
              setRunState(null);
              // Refresh the folder run so `active_job_id` flips to null
              // server-side; otherwise the re-attach effect would
              // immediately reopen the modal we just dismissed.
              queryClient.invalidateQueries({
                queryKey: ["folder-run", runId],
              });
            }
          }}
          queueCount={1}
          jobIds={runState.jobIds}
          queueEntryIds={runState.queueEntryIds}
          projectId={runId}
          mode="folder-run"
          deleteQueueEntriesOnClose={false}
          renderTerminalNextSteps={({ close, isClosing }) => {
            // Close, then wipe the cache (the run regenerated detections,
            // sequences, observations, files, and every derived stat), set
            // the server-side step, and navigate. Re-set the folder-run
            // entry so the layout doesn't flash a refetch.
            const goTo = (step: "labels" | "save") => async () => {
              await close();
              queryClient.invalidateQueries();
              const next = await folderRunsApi.updateStep(runId, step);
              queryClient.setQueryData(["folder-run", runId], next);
              navigate(`/folder-runs/${runId}/${step}`);
            };
            return (
              <>
                <NextStepRow
                  icon={Tag}
                  title={t("folderRun.finished.review", "Review and edit labels")}
                  description={t("folderRun.finished.reviewHelp", "The human-in-the-loop step: check and edit the label on each detection.")}
                  disabled={isClosing}
                  onClick={goTo("labels")}
                />
                <NextStepRow
                  icon={ArrowRight}
                  title={t("folderRun.finished.save", "Go straight to saving")}
                  description={t("folderRun.finished.saveHelp", "Keep the AI's labels and counts as they are and save the results or media copies for further analysis.")}
                  disabled={isClosing}
                  onClick={goTo("save")}
                />
              </>
            );
          }}
          renderTerminalFooter={({ close, isClosing }) => (
            <Button variant="outline" disabled={isClosing} onClick={close}>
              {t("common.close", "Close")}
            </Button>
          )}
        />
      )}
    </>
  );
}

function actionTooltip(
  folderReady: boolean,
  hasFolderPath: boolean,
): string {
  if (!hasFolderPath) return t("folderRun.start.pickFolder", "Pick a folder first");
  if (!folderReady) return t("folderRun.start.waitForScan", "Waiting for folder scan");
  return t("folderRun.start.prepareModels", "Models need preparing first");
}

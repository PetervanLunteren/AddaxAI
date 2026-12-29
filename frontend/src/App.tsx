/**
 * Main App component.
 *
 * Following DEVELOPERS.md principles:
 * - Simple, clear structure
 * - Type hints everywhere
 */

import { t } from "i18next";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { Trans } from "react-i18next";
import { QueryClientProvider, keepPreviousData, useQuery } from "@tanstack/react-query";
import {
  BrowserRouter,
  Routes,
  Route,
  Navigate,
  useLocation,
  useParams,
} from "react-router-dom";
import { Check, Loader2, X } from "lucide-react";
import { toast } from "sonner";
import { queryClient } from "./lib/query-client";
import { AppLayout } from "./components/layout/AppLayout";
import { ProjectsPage } from "./pages/ProjectsPage";
import { CompareModelsPage } from "./pages/CompareModelsPage";
import { AnalysesPage } from "./pages/AnalysesPage";
import DashboardLayout from "./pages/dashboard/DashboardLayout";
import DashboardOverview from "./pages/dashboard/DashboardOverview";
import DashboardExplore from "./pages/dashboard/DashboardExplore";
import { MapPage } from "./pages/MapPage";
import { TrendPage } from "./pages/TrendPage";
import { SpeciesRatesPage } from "./pages/SpeciesRatesPage";
import { DeploymentTimelinePage } from "./pages/DeploymentTimelinePage";
import { ActivityOverlapPage } from "./pages/ActivityOverlapPage";
import { ConfusionMatrixPage } from "./pages/ConfusionMatrixPage";
import { PerClassPerformancePage } from "./pages/PerClassPerformancePage";
import { CalibrationPage } from "./pages/CalibrationPage";
import LabelsPage from "./pages/LabelsPage";
import CountsPage from "./pages/CountsPage";
import ExportPage from "./pages/ExportPage";
import SettingsPage from "./pages/SettingsPage";
import SetupPage from "./pages/SetupPage";
import { SitesPage } from "./pages/SitesPage";
import { DeploymentsPage } from "./pages/DeploymentsPage";
import { HomePage } from "./pages/HomePage";
import { FolderRunLayout } from "./pages/folder-run/FolderRunLayout";
import { FolderRunModelStep } from "./pages/folder-run/FolderRunModelStep";
import { FolderRunLabelsStep } from "./pages/folder-run/FolderRunLabelsStep";
import { FolderRunCountsStep } from "./pages/folder-run/FolderRunCountsStep";
import { FolderRunSaveStep } from "./pages/folder-run/FolderRunSaveStep";
import { FolderRunResumeIndex } from "./pages/folder-run/FolderRunResumeIndex";
import { Button } from "./components/ui/button";
import { CrashBanner } from "./components/layout/CrashBanner";
import { MenuCommands } from "./components/layout/MenuCommands";
import { RouteErrorBoundary } from "./components/layout/RouteErrorBoundary";
import { EnvRebuildButton } from "./components/layout/EnvRebuildButton";
import { Toaster } from "./components/ui/sonner";
import { api } from "./lib/api-client";
import { setupApi } from "./api/setup";
import { useDataType } from "./lib/data-type";
import { projectsApi } from "./api/projects";
import AboutPage from "./pages/AboutPage";

interface ModelUpdate {
  model_id: string;
  friendly_name: string;
  emoji: string;
}

interface DriftedEnv {
  env_name: string;
}

interface ModelUpdatesResponse {
  new_models: ModelUpdate[];
  refreshed_models?: ModelUpdate[];
  drifted_models?: ModelUpdate[];
  drifted_envs?: DriftedEnv[];
  checked_at: string | null;
}

/**
 * Per-row state of the update list. Absent means idle. A failed update
 * has to be retryable, so the state it leaves behind must be replaceable
 * by the next click.
 */
type UpdateState =
  | { phase: "updating" }
  | { phase: "done" }
  | { phase: "error"; message: string };

/** Whether the app shows the setup screen. The gate sends every route
 *  there until setup is ready, so this is "setup is not done yet". */
function useOnSetupRoute(): boolean {
  return useLocation().pathname.startsWith("/setup");
}

function ModelUpdateToast() {
  const onSetupRoute = useOnSetupRoute();
  const [dismissed, setDismissed] = useState(false);
  const [updateStates, setUpdateStates] = useState<Record<string, UpdateState>>(
    {},
  );

  // Fetch model updates once on app load.
  const { data: updates } = useQuery({
    queryKey: ["model-updates"],
    queryFn: () => api.get<ModelUpdatesResponse>("/api/ml/updates"),
    staleTime: Infinity,
  });

  // Ask again when setup is done. The list was loaded at start, before
  // setup installed or rebuilt anything, and an env setup just built kept
  // its "Update now" (until 2026-11-12). Setup ends by leaving its screen,
  // so the cleanup of a run on that screen is the one place that sees it
  // happen: the setup page itself is unmounted by the gate first.
  useEffect(() => {
    if (!onSetupRoute) return;
    return () => {
      queryClient.invalidateQueries({ queryKey: ["model-updates"] });
    };
  }, [onSetupRoute]);

  const newModels = updates?.new_models ?? [];
  const driftedModels = updates?.drifted_models ?? [];
  const driftedEnvs = updates?.drifted_envs ?? [];
  const hasDrift = driftedModels.length > 0 || driftedEnvs.length > 0;
  const hasNew = newModels.length > 0;
  const hasAnything = hasNew || hasDrift;

  // Auto-dismiss after 10 s only when there's nothing actionable.
  // Drift entries have buttons the user is supposed to interact with;
  // those stay visible until the user dismisses them. Not counted while
  // the setup screen hides the notice, or it would expire unseen.
  useEffect(() => {
    if (onSetupRoute || !hasAnything || hasDrift) return;
    const timer = setTimeout(() => setDismissed(true), 10000);
    return () => clearTimeout(timer);
  }, [onSetupRoute, hasAnything, hasDrift]);

  // Hidden on the setup screen: setup installs or rebuilds what is
  // missing, and a second "Update now" beside it offers the same env
  // rebuild twice. The effect above asks again when setup is done, so
  // the notice then lists only what is left.
  if (onSetupRoute || dismissed || !hasAnything) {
    return null;
  }

  const setUpdateState = (id: string, state: UpdateState) => {
    setUpdateStates((prev) => ({ ...prev, [id]: state }));
  };

  // The endpoint only fetches the files that actually changed, never the
  // weights, so it answers in well under a second. That is why the result
  // is shown here instead of asking the user to restart.
  const handleUpdate = async (model: ModelUpdate) => {
    if (updateStates[model.model_id]?.phase === "updating") return;
    setUpdateState(model.model_id, { phase: "updating" });
    try {
      await api.post(`/api/ml/models/${model.model_id}/update`, {});
      setUpdateState(model.model_id, { phase: "done" });
    } catch (err) {
      setUpdateState(model.model_id, {
        phase: "error",
        message: err instanceof Error ? err.message : String(err),
      });
    }
  };

  // Env drift "Update now" goes through EnvRebuildButton, which uses the
  // backend's single guarded drift-rebuild path (install-env force_envs). The
  // env is global, so this needs no project context (the old version sent users
  // to a project's Settings page, which broke when no project was open).
  return (
    <div
      className="fixed bottom-4 right-4 z-50 w-96 rounded-lg border bg-popover p-4 text-popover-foreground shadow-lg animate-in slide-in-from-bottom-5"
      role="alert"
    >
      <div className="flex items-start gap-3">
        {/* min-w-0: a flex item is never narrower than its content by
            default, so the longest model name widened this column past the
            panel and pushed the Update buttons out of it. With it, the
            names truncate. */}
        <div className="min-w-0 flex-1 space-y-3">
          {hasNew && (
            <div>
              <div className="font-semibold text-sm mb-2">
                {t("updates.newModels", {
                  count: newModels.length,
                  defaultValue_one: "New model available",
                  defaultValue_other: "New models available",
                })}
              </div>
              <ul className="text-sm text-muted-foreground space-y-1">
                {newModels.slice(0, 3).map((model) => (
                  <li key={model.model_id}>
                    {model.emoji} {model.friendly_name}
                  </li>
                ))}
                {newModels.length > 3 && (
                  <li className="italic">{t("common.plusMore", "+ {{number}} more", { number: newModels.length - 3 })}</li>
                )}
              </ul>
            </div>
          )}

          {driftedModels.length > 0 && (
            <div>
              <div className="font-semibold text-sm mb-2">
                {t("updates.models", {
                  count: driftedModels.length,
                  defaultValue_one: "Update available",
                  defaultValue_other: "Updates available",
                })}
              </div>
              <ul className="text-sm text-muted-foreground space-y-1.5">
                {driftedModels.map((model) => {
                  const state = updateStates[model.model_id];
                  return (
                    <li key={model.model_id} className="space-y-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className="truncate">
                          {model.emoji} {model.friendly_name}
                        </span>
                        {state?.phase === "done" ? (
                          <span className="flex shrink-0 items-center gap-1 text-xs text-primary">
                            <Check className="h-3.5 w-3.5" />
                            {t("updates.state.updated", "Updated")}
                          </span>
                        ) : (
                          <Button
                            size="sm"
                            variant="outline"
                            className="min-h-7 shrink-0 px-2 py-0.5 text-xs"
                            disabled={state?.phase === "updating"}
                            onClick={() => handleUpdate(model)}
                          >
                            {state?.phase === "updating" ? (
                              <>
                                <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" />
                                {t("updates.state.updating", "Updating")}
                              </>
                            ) : state?.phase === "error" ? (
                              t("common.tryAgain", "Try again")
                            ) : (
                              t("common.update", "Update")
                            )}
                          </Button>
                        )}
                      </div>
                      {state?.phase === "error" && (
                        <p className="text-xs text-destructive">
                          {state.message}
                        </p>
                      )}
                    </li>
                  );
                })}
              </ul>
            </div>
          )}

          {driftedEnvs.length > 0 && (
            <div>
              <div className="font-semibold text-sm mb-2">
                {t("updates.environments", {
                  count: driftedEnvs.length,
                  defaultValue_one: "Environment update available",
                  defaultValue_other: "Environment updates available",
                })}
              </div>
              <p className="text-sm text-muted-foreground mb-2">
                {t("updates.environmentHelp", "The analysis environment ships a newer version than the one installed on this machine. Rebuild it to match this app version.")}
              </p>
              <ul className="text-xs text-muted-foreground space-y-0.5 mb-2">
                {driftedEnvs.map((env) => (
                  <li key={env.env_name} className="font-mono truncate">
                    env-{env.env_name}
                  </li>
                ))}
              </ul>
              <EnvRebuildButton
                envNames={driftedEnvs.map((env) => env.env_name)}
                onDone={() => setDismissed(true)}
              />
            </div>
          )}
        </div>
        <Button
          variant="ghost"
          size="icon"
          onClick={() => setDismissed(true)}
          className="h-6 w-6 shrink-0"
        >
          <X className="h-4 w-4" />
        </Button>
      </div>
    </div>
  );
}

/**
 * Fallback screen rendered when the backend stops responding to the
 * setup-status poll. Without this, the SetupGate would just return
 * null forever, leaving the user staring at a blank window with no
 * indication that anything went wrong (e.g. backend crashed during
 * startup, alembic migration failed, port collision).
 */
function BackendDownScreen({ onRetry }: { onRetry: () => void }) {
  return (
    <div className="min-h-screen flex items-center justify-center px-4">
      <div className="max-w-md text-center space-y-4">
        <h1 className="text-2xl font-bold tracking-tight">
          {t("backendDown.title", "Backend not responding")}
        </h1>
        <p className="text-sm text-muted-foreground">
          <Trans
            i18nKey="backendDown.help"
            defaults="AddaxAI's backend stopped responding. This usually means it crashed during startup or hit a database migration error. Check <log/> inside the app's data folder (by default <folder/>, or <windowsFolder/> on Windows) and report the issue if it persists."
            components={{
              log: <code className="text-xs">logs/backend.log</code>,
              folder: <code className="text-xs">~/AddaxAI</code>,
              windowsFolder: <code className="text-xs">%USERPROFILE%\AddaxAI</code>,
            }}
          />
        </p>
        <Button onClick={onRetry}>{t("backendDown.retry", "Retry now")}</Button>
      </div>
    </div>
  );
}

/**
 * Full-app gate. While the first-run setup wizard hasn't completed, every
 * route except /setup redirects to /setup. Once setup is ready, /setup
 * itself redirects out. Status is polled cheaply (every 5s here; the
 * SetupPage itself polls more aggressively at 1.5s while the wizard is
 * open).
 */
function SetupGate({ children }: { children: ReactNode }) {
  const onSetupRoute = useOnSetupRoute();
  // Sticky-ready flag. Once the backend reports `ready=true` at least
  // once in this session, we trust that setup is done and ignore later
  // transient `ready=false` polls. Real resets bounce the whole app
  // (Electron quit + relaunch), so the flag resets naturally and the
  // wizard still triggers on a genuinely-empty install. Without this,
  // any operation that briefly removes a default model weights file
  // flips setup-status to not-ready for the duration and yanks the user
  // back to the wizard mid-task.
  const everReadyRef = useRef(false);

  // Readiness is per data type, so the gate has to follow the live
  // value: the setup screen changes it without reloading.
  const dataType = useDataType();
  const { data, isLoading, isError, errorUpdatedAt, dataUpdatedAt, refetch } = useQuery({
    queryKey: ["setup-status", dataType],
    queryFn: () => setupApi.getStatus(dataType),
    // Changing the data type changes this key. Keep the last answer on
    // screen while the new one loads, or the gate renders nothing and
    // the whole setup screen flashes white.
    placeholderData: keepPreviousData,
    refetchInterval: 5000,
  });

  if (data?.ready) {
    everReadyRef.current = true;
  }
  const effectivelyReady = Boolean(data?.ready || everReadyRef.current);

  // Detect a persistently-down backend. A single flaky fetch shouldn't
  // fire this: we require either the very first fetch to fail (no
  // dataUpdatedAt yet) or the error to have continued for >= 15s with
  // no successful poll in between. The refetchInterval of 5s drives
  // the re-renders that re-evaluate this on the wall clock.
  const now = Date.now();
  const hasRecentData = dataUpdatedAt > 0 && now - dataUpdatedAt < 15_000;
  const persistentError =
    isError && errorUpdatedAt > 0 && !hasRecentData;

  if (persistentError) {
    return <BackendDownScreen onRetry={() => refetch()} />;
  }

  // Don't render anything until we know the setup state. Avoids a flash
  // of the projects page before redirecting to /setup.
  if (isLoading || !data) {
    return null;
  }

  if (!effectivelyReady && !onSetupRoute) {
    return <Navigate to="/setup" replace />;
  }

  if (effectivelyReady && onSetupRoute) {
    return <Navigate to="/" replace />;
  }

  // Crash banner is intentionally suppressed for the current beta —
  // it fires too eagerly and creates noise. The detection logic
  // (sentinel files + last-launch snapshot in Electron, banner
  // component in React) is kept fully wired so we can flip the flag
  // back to true to re-enable without re-implementing anything.
  const SHOW_CRASH_BANNER = false;
  return (
    <>
      {effectivelyReady && SHOW_CRASH_BANNER && <CrashBanner />}
      {children}
    </>
  );
}

/**
 * Project-index redirect. Sends users with imported data straight to
 * the Dashboard; brand-new projects (no files yet) land on the
 * Analyses page so the next step is obvious. Renders nothing while
 * the stats query is in flight to avoid a Dashboard-then-Analyses
 * flash.
 */
function ProjectIndexRoute() {
  const { projectId } = useParams<{ projectId: string }>();
  const { data, isLoading, isError } = useQuery({
    queryKey: ["project-stats", projectId],
    queryFn: () => projectsApi.getWithStats(projectId!),
    enabled: !!projectId,
  });

  if (isLoading) return null;
  const hasData = !isError && (data?.file_count ?? 0) > 0;
  return <Navigate to={hasData ? "dashboard" : "process"} replace />;
}

/**
 * Shows a toast when the Electron main process finishes auto-saving a
 * download to the Downloads folder (it no longer pops a Save dialog).
 * One toast per file, with a reveal-in-folder action. No-op in the
 * browser, where `electronAPI` is undefined and downloads behave normally.
 */
function DownloadCompleteToasts() {
  useEffect(() => {
    const api = window.electronAPI;
    if (!api?.onDownloadComplete) return;
    return api.onDownloadComplete(({ filename, path, success }) => {
      if (!success) {
        toast.error(t("download.failed", "Could not save {{filename}}", { filename }));
        return;
      }
      toast.success(t("download.saved", "Saved {{filename}} to Downloads", { filename }), {
        action: {
          label: t("download.show", "Show in folder"),
          onClick: () => void api.showItemInFolder(path),
        },
      });
    });
  }, []);
  return null;
}

function App() {
  return (
    <QueryClientProvider client={queryClient}>
      {/* useTransitions off: filters and search text live in the URL, and
          React Router 7 would otherwise update it at low priority, which
          React advises against for a text field (typed letters can drop).
          This is the timing of React Router 6. */}
      <BrowserRouter useTransitions={false}>
        <SetupGate>
          <RouteErrorBoundary>
          <Routes>
            <Route path="/setup" element={<SetupPage />} />
            <Route path="/about" element={<AboutPage />} />
            <Route path="/" element={<HomePage />} />

            {/* New folder-run: project id does not exist yet. The
                Setup page handles the no-runId case by creating a
                project on Start analysis. */}
            <Route path="/folder-runs/new" element={<FolderRunLayout />}>
              <Route index element={<FolderRunModelStep />} />
            </Route>

            {/* Existing / resumed folder run. Hitting the bare id
                redirects to the persisted step. */}
            <Route path="/folder-runs/:runId" element={<FolderRunLayout />}>
              <Route index element={<FolderRunResumeIndex />} />
              <Route path="setup" element={<FolderRunModelStep />} />
              <Route path="labels" element={<FolderRunLabelsStep />} />
              <Route path="counts" element={<FolderRunCountsStep />} />
              <Route path="save" element={<FolderRunSaveStep />} />
            </Route>

            <Route path="/projects" element={<ProjectsPage />} />
            <Route path="/compare-models" element={<CompareModelsPage />} />

            {/* Project routes with sidebar */}
            <Route path="/projects/:projectId" element={<AppLayout />}>
              <Route index element={<ProjectIndexRoute />} />
              <Route path="process" element={<AnalysesPage />} />
              <Route path="labels" element={<LabelsPage />} />
              <Route path="counts" element={<CountsPage />} />
              <Route path="dashboard" element={<DashboardLayout />}>
                <Route index element={<DashboardOverview />} />
                <Route path="explore" element={<DashboardExplore />} />
              </Route>
              <Route path="insights" element={<Navigate to="map" replace />} />
              <Route path="insights/map" element={<MapPage />} />
              <Route path="insights/trend" element={<TrendPage />} />
              <Route path="insights/species-rates" element={<SpeciesRatesPage />} />
              <Route path="insights/timeline" element={<DeploymentTimelinePage />} />
              <Route path="insights/activity-overlap" element={<ActivityOverlapPage />} />
              <Route path="insights/confusion-matrix" element={<ConfusionMatrixPage />} />
              <Route path="insights/per-class-performance" element={<PerClassPerformancePage />} />
              <Route path="insights/calibration" element={<CalibrationPage />} />
              <Route path="sites" element={<SitesPage />} />
              <Route path="deployments" element={<DeploymentsPage />} />
              <Route path="export" element={<ExportPage />} />
              <Route path="settings" element={<SettingsPage />} />
              {/* A mistyped or outdated project URL lands on the
                  dashboard instead of a blank window. "../": since
                  React Router 7 a link in a "*" route starts from the
                  unknown address itself, so "dashboard" alone would
                  redirect to an unknown address again, without end. */}
              <Route path="*" element={<Navigate to="../dashboard" replace />} />
            </Route>

            {/* Same safety net outside a project. */}
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
          </RouteErrorBoundary>
        </SetupGate>

        {/* Native menu command bridge (Electron only) + global toasts */}
        <MenuCommands />
        <ModelUpdateToast />
        <DownloadCompleteToasts />
        <Toaster />
      </BrowserRouter>
    </QueryClientProvider>
  );
}

export default App;

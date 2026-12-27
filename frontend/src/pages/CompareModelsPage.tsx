/**
 * "Compare models": run two species models on one folder and see where
 * they agree. Outside projects and folder runs, because it is a one-off
 * and stores nothing with either.
 *
 * One page with three states, read from the backend (`comparisonsApi.
 * current`), so it opens the same after a reload or a restart: the form,
 * a run in its progress window, or the last result. The result stays until
 * the user closes it, and closing is the only thing that asks first.
 */

import { t } from "i18next";
import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Loader2 } from "lucide-react";
import { useForm } from "react-hook-form";

import { comparisonsApi, NO_COMPARISON, type ComparisonState } from "../api/comparisons";
import { modelsApi } from "../api/models";
import type { ComparisonRequest } from "../api/types";
import { ComparisonForm } from "../components/compare/ComparisonForm";
import { ComparisonResultView } from "../components/compare/ComparisonResultView";
import { ComparisonRunModal } from "../components/compare/ComparisonRunModal";
import type { CompareForm } from "../components/compare/ComparisonSideFields";
import { HomeButton } from "../components/layout/HomeButton";
import { PageHeader } from "../components/layout/PageHeader";
import { DownloadMenu } from "../components/plots/DownloadMenu";
import { Button } from "../components/ui/button";
import { Callout } from "../components/ui/callout";
import { TypeToConfirmDialog } from "../components/ui/type-to-confirm-dialog";
import { fileSlug, saveCsv } from "../lib/insights-csv";
import { emptySide, levelsCsv, pairsCsv } from "../lib/model-compare";
import { basename } from "../lib/path-utils";

const QUERY_KEY = ["comparison"];

export function CompareModelsPage() {
  const queryClient = useQueryClient();
  const [closeOpen, setCloseOpen] = useState(false);
  // Kept here and not in the form, so a cancelled, failed or closed
  // comparison leads back to the settings it had.
  const form = useForm<CompareForm>({
    defaultValues: { folder: "", model_a: emptySide(), model_b: emptySide() },
  });

  // Read when the page opens and when a run completes, never in between:
  // a refetch on focus would take away the window that says why a run failed.
  const { data, error, isLoading, refetch } = useQuery({
    queryKey: QUERY_KEY,
    queryFn: comparisonsApi.current,
    refetchOnMount: "always",
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
  });
  const setState = (state: ComparisonState) => queryClient.setQueryData(QUERY_KEY, state);

  const { data: models = [] } = useQuery({
    queryKey: ["models", "classification"],
    queryFn: modelsApi.listClassificationModels,
  });
  const namesOf = (request: ComparisonRequest) => {
    const name = (id: string) => models.find((m) => m.model_id === id)?.friendly_name ?? id;
    return { a: name(request.model_a.model_id), b: name(request.model_b.model_id) };
  };

  const close = useMutation({
    mutationFn: comparisonsApi.close,
    onSuccess: () => {
      setCloseOpen(false);
      setState(NO_COMPARISON);
    },
  });

  const running = data?.running;
  const finished = data?.finished;
  const save = (what: string, csv: string) =>
    saveCsv(`${what}-${fileSlug(basename(finished!.request.folder))}`, csv);

  return (
    <div className="min-h-screen">
      <PageHeader
        leading={
          <>
            <HomeButton />
            <img src="/branding/logo-mark.png" alt="AddaxAI" className="h-12 w-12 shrink-0" />
          </>
        }
        title={t("compare.page.title", "Compare models")}
        subtitle={t("compare.page.help", "Run two species models on one folder and see where they agree")}
        actions={
          finished && (
            <>
              <DownloadMenu
                items={[
                  {
                    id: "levels",
                    label: t("compare.download.levels", "Agreement per level (CSV)"),
                    onSelect: () =>
                      save("model-agreement", levelsCsv(finished.result, finished.request)),
                  },
                  {
                    id: "pairs",
                    label: t("compare.download.pairs", "Label pairs (CSV)"),
                    onSelect: () =>
                      save("model-label-pairs", pairsCsv(finished.result, finished.request)),
                  },
                ]}
              />
              <Button variant="outline" onClick={() => setCloseOpen(true)}>
                {t("common.close", "Close")}
              </Button>
            </>
          )
        }
      />
      <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
        {isLoading ? (
          <Loader2 className="h-5 w-5 animate-spin text-muted-foreground" />
        ) : error ? (
          <Callout
            variant="error"
            action={
              <Button variant="outline" onClick={() => refetch()}>
                {t("common.tryAgain", "Try again")}
              </Button>
            }
          >
            {error.message}
          </Callout>
        ) : finished ? (
          <ComparisonResultView
            run={finished}
            result={finished.result}
            modelNames={namesOf(finished.request)}
          />
        ) : (
          <div className="space-y-6">
            {data?.failure && (
              <Callout variant="error" title={t("compare.page.lastFailed", "The last comparison failed")}>
                {data.failure}
              </Callout>
            )}
            <ComparisonForm
              form={form}
              onStarted={(id, request) =>
                setState({ ...NO_COMPARISON, running: { id, request } })
              }
            />
          </div>
        )}
      </main>
      {running && !error && (
        <ComparisonRunModal
          key={running.id}
          run={running}
          modelNames={namesOf(running.request)}
          onCompleted={() => refetch()}
          onClose={() => setState(NO_COMPARISON)}
        />
      )}
      {finished && (
        <TypeToConfirmDialog
          open={closeOpen}
          onOpenChange={setCloseOpen}
          title={t("compare.close.title", "Close this comparison?")}
          description={t("compare.close.help", "A comparison is a one-off and is not stored. Once closed it is gone, and you have to run it again to see it. Download the CSV files first if you want to keep the numbers.")}
          confirmWord="CLOSE"
          confirmLabel={t("compare.close.confirm", "Close comparison")}
          variant="warning"
          onConfirm={() => close.mutate(finished.id)}
          isPending={close.isPending}
          error={close.error?.message ?? null}
        />
      )}
    </div>
  );
}

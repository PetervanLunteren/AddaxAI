/**
 * The result of a comparison: what was compared, the agreement per level,
 * and the label pairs. It says where the two models agree, never which of
 * them is right: nobody verified these boxes.
 */

import { t } from "i18next";
import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";

import { modelsApi } from "../../api/models";
import type { ComparisonRun } from "../../api/comparisons";
import type { ComparisonResult, ComparisonSide } from "../../api/types";
import { agreeShare, levelLabel, listedExclusions, taxaListLabels } from "../../lib/model-compare";
import { formatNumber } from "../../lib/numbers";
import { basename } from "../../lib/path-utils";
import { formatShare } from "../../lib/share";
import { LogTable, labelForType } from "../analyses/RunQueueModal";
import { Callout } from "../ui/callout";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "../ui/card";
import { Progress } from "../ui/progress";
import { StartTruncatedPath } from "../ui/start-truncated-path";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "../ui/table";
import { ComparisonPairs } from "./ComparisonPairs";

/** A side's species selection in words, with the labels it is made of, so
 *  the same model on both sides can be told apart. */
function useSelectionText(side: ComparisonSide): string {
  const { data: geofence } = useQuery({
    queryKey: ["model-geofence", side.model_id],
    queryFn: () => modelsApi.getModelGeofence(side.model_id),
    enabled: !!side.country_code,
    staleTime: Infinity,
  });
  const nameOf = (codes: Record<string, string> | null | undefined, code: string) =>
    Object.entries(codes ?? {}).find(([, value]) => value === code)?.[0] ?? code;

  if (side.taxa_rows.length > 0) {
    const labels = taxaListLabels(side);
    return t("compare.selection.taxaList", {
      count: labels.length,
      labels: labels.join(", "),
      defaultValue_one: "Custom taxa list, {{count}} label: {{labels}}",
      defaultValue_other: "Custom taxa list, {{count}} labels: {{labels}}",
    });
  }
  const parts: string[] = [];
  if (side.country_code) parts.push(nameOf(geofence?.countries, side.country_code));
  if (side.state_code) parts.push(nameOf(geofence?.us_states, side.state_code));
  if (side.excluded_classes.length > 0) {
    const excluded = t("compare.selection.excluded", {
      count: side.excluded_classes.length,
      defaultValue_one: "{{count}} label excluded",
      defaultValue_other: "{{count}} labels excluded",
    });
    const names = listedExclusions(side).join(", ");
    parts.push(names ? `${excluded} (${names})` : excluded);
  }
  return parts.length > 0 ? parts.join(", ") : t("taxonomy.field.allLabels", "All labels");
}

export function ComparisonResultView({
  run,
  result,
  modelNames,
}: {
  run: ComparisonRun;
  result: ComparisonResult;
  modelNames: { a: string; b: string };
}) {
  const { folder, model_a, model_b } = run.request;
  const selectionA = useSelectionText(model_a);
  const selectionB = useSelectionText(model_b);
  const usesTaxaList = model_a.taxa_rows.length > 0 || model_b.taxa_rows.length > 0;
  const logRows = useMemo(
    () =>
      result.warnings.map((w) => ({
        severity: "warning" as const,
        type: w.type,
        typeLabel: labelForType(w.type),
        deployment: basename(folder) || folder,
        detail: w.path,
      })),
    [result.warnings, folder],
  );

  return (
    <div className="space-y-6">
      <Card>
        <CardContent className="space-y-4 p-6">
          <dl className="grid gap-4 text-sm sm:grid-cols-2 lg:grid-cols-4">
            <div className="min-w-0">
              <dt className="text-muted-foreground">{t("folderRun.folder.label", "Folder")}</dt>
              <dd className="font-medium">
                <StartTruncatedPath path={folder} />
              </dd>
            </div>
            <div>
              <dt className="text-muted-foreground">{t("compare.result.boxes", "Animals compared")}</dt>
              <dd className="font-medium">{formatNumber(result.boxes)}</dd>
            </div>
            <div>
              <dt className="text-muted-foreground">{t("compare.side.a", "Model A")}</dt>
              <dd className="font-medium">{modelNames.a}</dd>
              <dd className="line-clamp-3 text-muted-foreground" title={selectionA}>{selectionA}</dd>
            </div>
            <div>
              <dt className="text-muted-foreground">{t("compare.side.b", "Model B")}</dt>
              <dd className="font-medium">{modelNames.b}</dd>
              <dd className="line-clamp-3 text-muted-foreground" title={selectionB}>{selectionB}</dd>
            </div>
          </dl>
          <p className="text-sm text-muted-foreground">
            {t("compare.result.help", "Both models named the same detected animals. An animal in a photo counts once per photo, and an animal followed through a video counts once. Smoothing is not applied, so a project can show other labels. Agreement does not tell which model is right.")}{" "}
            {usesTaxaList &&
              t("compare.result.taxaList", "With a taxa list, the result can show labels that are not in the list, such as \"carnivorous mammal\", as in a project.")}
          </p>
        </CardContent>
      </Card>

      {logRows.length > 0 && <LogTable rows={logRows} />}

      {result.boxes === 0 ? (
        <Callout variant="info">
          {t("compare.result.empty", "No animals were found in this folder, so there is nothing to compare.")}
        </Callout>
      ) : (
        <>
          <Card>
            <CardHeader>
              <CardTitle className="text-lg">{t("compare.levels.title", "Agreement per level")}</CardTitle>
              <CardDescription>
                {t("compare.levels.help", "How many animals each model named at a level, and how many got the same name there and at every level above it. The percentage is of the animals both models named.")}
              </CardDescription>
            </CardHeader>
            <CardContent>
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>{t("compare.levels.level", "Level")}</TableHead>
                    <TableHead className="text-right">{t("compare.levels.namedA", "Named by A")}</TableHead>
                    <TableHead className="text-right">{t("compare.levels.namedB", "Named by B")}</TableHead>
                    <TableHead className="text-right">{t("compare.levels.namedBoth", "Named by both")}</TableHead>
                    <TableHead className="text-right">{t("compare.levels.agree", "Agree")}</TableHead>
                    <TableHead className="w-36">{t("compare.levels.agreeShare", "Agree (%)")}</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {result.levels.map((l) => {
                    const share = agreeShare(l);
                    return (
                      <TableRow key={l.level}>
                        <TableCell className="font-medium">
                          {levelLabel(l.level)}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">{formatNumber(l.named_a)}</TableCell>
                        <TableCell className="text-right tabular-nums">{formatNumber(l.named_b)}</TableCell>
                        <TableCell className="text-right tabular-nums">{formatNumber(l.named_both)}</TableCell>
                        <TableCell className="text-right tabular-nums">{formatNumber(l.agree)}</TableCell>
                        <TableCell>
                          {share === null ? (
                            "-"
                          ) : (
                            <div className="flex items-center gap-2">
                              <Progress value={share * 100} className="h-1.5 flex-1" />
                              <span className="w-10 text-right tabular-nums">{formatShare(share)}</span>
                            </div>
                          )}
                        </TableCell>
                      </TableRow>
                    );
                  })}
                </TableBody>
              </Table>
            </CardContent>
          </Card>
          <ComparisonPairs comparisonId={run.id} pairs={result.pairs} />
        </>
      )}
    </div>
  );
}

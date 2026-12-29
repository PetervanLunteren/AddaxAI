/**
 * The label pairs of a comparison: "A says X, B says Y", how often, and
 * down to which level the two agree. A pair opens to its ranks and a few
 * example crops.
 */

import { t } from "i18next";
import { Fragment, useMemo, useState } from "react";
import { ArrowDown, ArrowUp, ChevronRight, ImageOff } from "lucide-react";

import { comparisonsApi } from "../../api/comparisons";
import type { ComparisonPair } from "../../api/types";
import {
  LEVELS,
  levelLabel,
  pairRows,
  rankMatch,
  rankName,
  sortPairs,
  type PairRow,
  type PairSortField,
  type SortDir,
} from "../../lib/model-compare";
import { formatNumber } from "../../lib/numbers";
import { basename } from "../../lib/path-utils";
import { cn } from "../../lib/utils";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "../ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "../ui/table";

/** One example crop. The photo may have moved since the run. */
function Crop({ src, file }: { src: string; file: string }) {
  const [missing, setMissing] = useState(false);
  return (
    <figure className="w-40 space-y-1">
      {missing ? (
        <div className="flex aspect-square w-full flex-col items-center justify-center gap-2 rounded-md border bg-muted p-2 text-center text-xs text-muted-foreground">
          <ImageOff className="h-4 w-4" />
          {t("compare.pairs.noCrop", "The file was moved or cannot be read")}
        </div>
      ) : (
        <img
          src={src}
          alt={basename(file)}
          onError={() => setMissing(true)}
          className="aspect-square w-full rounded-md border bg-muted object-contain"
        />
      )}
      <figcaption className="truncate text-xs text-muted-foreground" title={file}>
        {basename(file)}
      </figcaption>
    </figure>
  );
}

function PairDetails({ comparisonId, row }: { comparisonId: string; row: PairRow }) {
  return (
    <div className="flex flex-wrap gap-8 py-2">
      <table className="self-start text-sm">
        <thead>
          <tr className="text-left text-muted-foreground">
            <th className="py-1 pl-2 pr-6 font-medium">{t("compare.levels.level", "Level")}</th>
            <th className="py-1 pr-6 font-medium">{t("compare.side.a", "Model A")}</th>
            <th className="py-1 pr-2 font-medium">{t("compare.side.b", "Model B")}</th>
          </tr>
        </thead>
        <tbody>
          {LEVELS.map((level) => {
            const match = rankMatch(row, level);
            return (
              <tr
                key={level}
                className={cn(
                  match === "same" && "bg-success-subtle",
                  match === "different" && "bg-warning-subtle",
                )}
              >
                <th className="py-1 pl-2 pr-6 text-left font-normal text-muted-foreground">{levelLabel(level)}</th>
                <td className="py-1 pr-6">{rankName(row.a, level) ?? "-"}</td>
                <td className="py-1 pr-2">{rankName(row.b, level) ?? "-"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <div className="flex flex-wrap gap-4">
        {row.examples.map((e) => (
          <Crop
            key={`${e.image}-${e.box}`}
            src={comparisonsApi.cropUrl(comparisonId, e.image, e.box)}
            file={e.file}
          />
        ))}
      </div>
    </div>
  );
}

export function ComparisonPairs({
  comparisonId,
  pairs,
}: {
  comparisonId: string;
  pairs: ComparisonPair[];
}) {
  const [sort, setSort] = useState<{ field: PairSortField; dir: SortDir }>({
    field: "count",
    dir: "desc",
  });
  const [open, setOpen] = useState<Set<string>>(new Set());
  const rows = useMemo(() => pairRows(pairs), [pairs]);
  const sorted = useMemo(() => sortPairs(rows, sort.field, sort.dir), [rows, sort]);

  const toggleOpen = (key: string) =>
    setOpen((prev) => {
      const next = new Set(prev);
      if (!next.delete(key)) next.add(key);
      return next;
    });

  const head = (field: PairSortField, label: string, alignRight = false) => {
    const active = sort.field === field;
    const Arrow = sort.dir === "asc" ? ArrowUp : ArrowDown;
    return (
      <TableHead
        aria-sort={active ? (sort.dir === "asc" ? "ascending" : "descending") : undefined}
        className={cn(alignRight && "text-right")}
      >
        <button
          type="button"
          className="font-medium hover:text-foreground"
          onClick={() =>
            setSort({
              field,
              // Names start at A, numbers and levels at the most.
              dir: active
                ? sort.dir === "asc" ? "desc" : "asc"
                : field === "nameA" || field === "nameB" ? "asc" : "desc",
            })
          }
        >
          {label}
          {active && <Arrow className="ml-1 inline h-3.5 w-3.5" />}
        </button>
      </TableHead>
    );
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-lg">{t("compare.pairs.title", "Label pairs")}</CardTitle>
        <CardDescription>
          {t("compare.pairs.help", "What the two models said about the same animal. Open a pair to see its ranks and a few examples. Green is the same name, yellow a different one.")}
        </CardDescription>
      </CardHeader>
      <CardContent>
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead className="w-10" />
              {head("nameA", t("compare.pairs.aSays", "Model A says"))}
              {head("nameB", t("compare.pairs.bSays", "Model B says"))}
              {head("count", t("compare.pairs.count", "Animals"), true)}
              {head("level", t("compare.pairs.agreeTo", "Agree down to"))}
            </TableRow>
          </TableHeader>
          <TableBody>
            {sorted.map((row) => {
              const key = JSON.stringify([row.a?.label, row.b?.label]);
              const isOpen = open.has(key);
              return (
                <Fragment key={key}>
                  <TableRow className="cursor-pointer" onClick={() => toggleOpen(key)}>
                    <TableCell>
                      {/* The row takes the click; the button is for the keyboard. */}
                      <button
                        type="button"
                        aria-expanded={isOpen}
                        aria-label={t("compare.pairs.open", "Ranks and examples of {{a}} and {{b}}", { a: row.nameA, b: row.nameB })}
                      >
                        <ChevronRight className={cn("h-4 w-4 transition-transform", isOpen && "rotate-90")} />
                      </button>
                    </TableCell>
                    <TableCell className="font-medium">{row.nameA}</TableCell>
                    <TableCell className="font-medium">{row.nameB}</TableCell>
                    <TableCell className="text-right tabular-nums">{formatNumber(row.count)}</TableCell>
                    <TableCell>
                      {row.lowest_agreeing_level
                        ? levelLabel(row.lowest_agreeing_level)
                        : t("compare.pairs.noLevel", "No level")}
                    </TableCell>
                  </TableRow>
                  {isOpen && (
                    <TableRow className="hover:bg-transparent">
                      <TableCell />
                      <TableCell colSpan={4}>
                        <PairDetails comparisonId={comparisonId} row={row} />
                      </TableCell>
                    </TableRow>
                  )}
                </Fragment>
              );
            })}
          </TableBody>
        </Table>
      </CardContent>
    </Card>
  );
}

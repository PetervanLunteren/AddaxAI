/**
 * What the "Compare models" page shows for each state of a comparison,
 * and that the two downloads carry the numbers on the screen.
 */

import { beforeEach, describe, expect, it, vi } from "vitest";

import { comparisonsApi, NO_COMPARISON } from "../api/comparisons";
import type {
  ComparisonLabel,
  ComparisonPair,
  ComparisonRequest,
  ComparisonResult,
  JobResponse,
} from "../api/types";
import { api, ApiError } from "./api-client";
import {
  comparisonRows,
  emptySide,
  lacksSpeciesChoice,
  LEVELS,
  levelsCsv,
  pairRows,
  pairsCsv,
  rankMatch,
  sideRequest,
  sortPairs,
} from "./model-compare";

// The real module starts the logger, which needs a browser.
vi.mock("./api-client", () => ({
  API_BASE_URL: "",
  ApiError: class extends Error {
    status: number;
    constructor(status: number, _detail: unknown, message: string) {
      super(message);
      this.status = status;
    }
  },
  api: { get: vi.fn(), delete: vi.fn() },
}));

const FOX: ComparisonLabel = {
  label: "red fox",
  common_name: "Red fox",
  scientific_name: "V. vulpes",
  ranks: { class: "mammalia", order: "carnivora", family: "canidae", genus: "vulpes", species: "vulpes" },
};
const CARNIVORE: ComparisonLabel = {
  label: "carnivorous mammal",
  common_name: "Carnivorous mammal",
  scientific_name: "Carnivora",
  ranks: { class: "mammalia", order: "carnivora" },
};
const BIRD: ComparisonLabel = {
  label: "bird",
  common_name: "Bird",
  scientific_name: "Aves",
  ranks: { class: "aves" },
};

const pair = (
  a: ComparisonLabel | null,
  b: ComparisonLabel | null,
  count: number,
  level: ComparisonPair["lowest_agreeing_level"],
): ComparisonPair => ({ a, b, count, lowest_agreeing_level: level, examples: [] });

const REQUEST: ComparisonRequest = {
  folder: "/photos/site, 1",
  model_a: sideRequest(emptySide("A-v1")),
  model_b: sideRequest(emptySide("B-v1")),
};
const RESULT: ComparisonResult = {
  boxes: 7,
  levels: [
    { level: "class", named_a: 7, named_b: 6, named_both: 6, agree: 5 },
    { level: "genus", named_a: 4, named_b: 0, named_both: 0, agree: 0 },
  ],
  pairs: [pair(FOX, FOX, 4, "species"), pair(FOX, null, 1, null)],
  warnings: [],
};
const job = (id: string, status: string) =>
  ({ id, status, payload: REQUEST }) as unknown as JobResponse;

describe("comparisonsApi.current", () => {
  const get = vi.mocked(api.get);
  beforeEach(() => get.mockReset());

  it("opens on the form when nothing was compared, or every run failed", async () => {
    get.mockResolvedValueOnce([]);
    expect(await comparisonsApi.current()).toEqual(NO_COMPARISON);
    get.mockResolvedValueOnce([job("2", "cancelled"), job("1", "failed")]);
    expect(await comparisonsApi.current()).toEqual(NO_COMPARISON);
    get.mockResolvedValueOnce([{ ...job("1", "failed"), error: "" }]);
    expect((await comparisonsApi.current()).failure).toBe("Unknown error");
  });

  it("says why the last run failed when the page was not open", async () => {
    get.mockResolvedValueOnce([
      { ...job("2", "failed"), error: "AddaxAI was closed" },
      job("1", "completed"),
    ]);
    expect(await comparisonsApi.current()).toEqual({
      ...NO_COMPARISON,
      failure: "AddaxAI was closed",
    });
  });

  it.each(["running", "pending"])("opens on a %s comparison", async (status) => {
    get.mockResolvedValueOnce([job("2", status), job("1", "completed")]);
    expect(await comparisonsApi.current()).toEqual({
      ...NO_COMPARISON,
      running: { id: "2", request: REQUEST },
    });
  });

  it("shows the last finished result again", async () => {
    get.mockResolvedValueOnce([job("2", "completed"), job("1", "completed")]);
    get.mockResolvedValueOnce(RESULT);
    expect(await comparisonsApi.current()).toEqual({
      ...NO_COMPARISON,
      finished: { id: "2", request: REQUEST, result: RESULT },
    });
    expect(get).toHaveBeenLastCalledWith("/api/comparisons/2");
  });

  it("skips the jobs an imported project brought, which have no request", async () => {
    const imported = (id: string, status: string) => ({ ...job(id, status), payload: null });
    get.mockResolvedValueOnce([
      imported("4", "running"),
      imported("3", "completed"),
      job("1", "completed"),
    ]);
    get.mockResolvedValueOnce(RESULT);
    expect((await comparisonsApi.current()).finished?.id).toBe("1");
  });

  it("opens on the form once the result is closed, but not on another error", async () => {
    get.mockResolvedValueOnce([job("1", "completed")]);
    get.mockRejectedValueOnce(new ApiError(404, "Not Found", "closed"));
    expect(await comparisonsApi.current()).toEqual(NO_COMPARISON);
    get.mockResolvedValueOnce([job("1", "completed")]);
    get.mockRejectedValueOnce(new ApiError(500, "Server Error", "broken"));
    await expect(comparisonsApi.current()).rejects.toThrow("broken");
  });

  it("closes with a DELETE", async () => {
    await comparisonsApi.close("1");
    expect(api.delete).toHaveBeenCalledWith("/api/comparisons/1");
  });
});

describe("the form", () => {
  it("sends the country as the backend's code", () => {
    const side = { ...emptySide("M"), country_code: "NLD", excluded_classes: ["dog"] };
    expect(sideRequest(side)).toEqual({
      model_id: "M",
      excluded_classes: ["dog"],
      country_code: "NLD",
      state_code: null,
      taxa_rows: [],
    });
  });

  it("asks a choice only of a model with countries", () => {
    expect(lacksSpeciesChoice(emptySide("M"), true)).toBe(true);
    expect(lacksSpeciesChoice(emptySide("M"), false)).toBe(false);
    expect(lacksSpeciesChoice({ ...emptySide("M"), country_code: "NLD" }, true)).toBe(false);
  });
});

describe("comparisonRows", () => {
  const phases = (videoCount: number, imageCount: number, sameModel: boolean) =>
    comparisonRows({ videoCount, imageCount }, sameModel).map((r) => r.phase);

  it("has one row per kind of file and per model", () => {
    expect(phases(1, 2, false)).toEqual(["video_detection", "image_detection", "model_a", "model_b"]);
    expect(phases(0, 2, false)).toEqual(["image_detection", "model_a", "model_b"]);
  });

  it("has one model row when both sides use the same model", () => {
    expect(phases(0, 2, true)).toEqual(["image_detection", "model_a"]);
  });
});

describe("label pairs", () => {
  it("follow the species names setting and name a box without a label", () => {
    const pairs = [pair(FOX, null, 1, null)];
    expect(pairRows(pairs, "common")[0]).toMatchObject({ nameA: "Red fox", nameB: "No label" });
    expect(pairRows(pairs, "scientific")[0].nameA).toBe("V. vulpes");
  });

  it("tell two labels with one name apart, only on the side that has both", () => {
    const male = { ...FOX, label: "red_fox_male" };
    const rows = pairRows([pair(FOX, FOX, 2, "species"), pair(male, FOX, 1, "species")], "common");
    expect(rows.map((r) => r.nameA)).toEqual(["Red fox (red fox)", "Red fox (red fox male)"]);
    expect(rows.map((r) => r.nameB)).toEqual(["Red fox", "Red fox"]);
  });

  it("sort by name, count and level, the most frequent first on a tie", () => {
    const rows = pairRows(
      [
        pair(FOX, FOX, 1, "species"),
        pair(BIRD, FOX, 9, null),
        pair(CARNIVORE, FOX, 5, "order"),
        pair(FOX, BIRD, 3, null),
      ],
      "common",
    );
    const counts = (...by: ["nameA" | "count" | "level", "asc" | "desc"]) =>
      sortPairs(rows, ...by).map((r) => r.count);
    expect(counts("count", "desc")).toEqual([9, 5, 3, 1]);
    expect(counts("count", "asc")).toEqual([1, 3, 5, 9]);
    expect(counts("nameA", "asc")).toEqual([9, 5, 3, 1]);
    expect(counts("level", "asc")).toEqual([9, 3, 5, 1]);
    expect(counts("level", "desc")).toEqual([1, 5, 9, 3]);
  });
});

describe("rankMatch", () => {
  const matches = (...args: Parameters<typeof pair>) =>
    LEVELS.map((level) => rankMatch(pair(...args), level));
  // The same species word under another genus is another species.
  const OTHER_GENUS: ComparisonLabel = { ...FOX, ranks: { ...FOX.ranks, genus: "urocyon" } };

  it("marks where two labels part", () => {
    expect(matches(FOX, FOX, 1, "species")).toEqual(["same", "same", "same", "same", "same"]);
    expect(matches(FOX, OTHER_GENUS, 1, "family")).toEqual(["same", "same", "same", "different", "different"]);
  });

  it("does not call a model that stops higher up different", () => {
    expect(matches(FOX, CARNIVORE, 1, "order")).toEqual(["same", "same", null, null, null]);
    expect(matches(null, BIRD, 1, null)).toEqual([null, null, null, null, null]);
  });

  it("does not call a name the same below a level that is not equal", () => {
    const noOrder = { ...FOX, ranks: { ...FOX.ranks, order: undefined } };
    expect(matches(FOX, noOrder, 1, "class")).toEqual(["same", null, null, null, null]);
  });
});

describe("the CSV files", () => {
  const RUN_COLUMNS =
    "folder,model_a,a_country,a_state,a_excluded_count,a_excluded_labels,a_taxa_list," +
    "model_b,b_country,b_state,b_excluded_count,b_excluded_labels,b_taxa_list";
  const RUN = '"/photos/site, 1",A-v1,,,0,,,B-v1,,,0,,';

  it("levels", () => {
    expect(levelsCsv(RESULT, REQUEST).trim().split(/\r?\n/)).toEqual([
      `level,named_by_a,named_by_b,named_by_both,agree,agree_share,boxes,${RUN_COLUMNS}`,
      `class,7,6,6,5,0.8333,7,${RUN}`,
      // Nothing to agree on, so no share instead of 0.
      `genus,4,0,0,0,,7,${RUN}`,
    ]);
  });

  it("say which side had which selection when both use one model", () => {
    const request: ComparisonRequest = {
      folder: "/photos",
      model_a: { ...REQUEST.model_a, country_code: "SVN", excluded_classes: ["dog", "cat"] },
      model_b: {
        ...REQUEST.model_a,
        taxa_rows: [
          { latin: "cervidae", label: "deer" },
          { latin: "cervus", label: "deer" },
          { latin: "vulpes", label: "fox" },
        ],
      },
    };
    expect(levelsCsv(RESULT, request)).toContain("/photos,A-v1,SVN,,2,dog; cat,,A-v1,,,0,,deer; fox");
  });

  it("only count the exclusions of a country, which are over a thousand", () => {
    const excluded_classes = Array.from({ length: 1846 }, (_, i) => `species ${i}`);
    const model_a = { ...REQUEST.model_a, country_code: "SVN", excluded_classes };
    expect(levelsCsv(RESULT, { ...REQUEST, model_a })).toContain("A-v1,SVN,,1846,,,B-v1");
  });

  it("pairs, with the full Latin name and empty cells without a label", () => {
    const [header, both, one] = pairsCsv(RESULT, REQUEST).trim().split(/\r?\n/);
    expect(header).toBe(
      "a_label,a_common_name,a_scientific_name,a_class,a_order,a_family,a_genus,a_species," +
        "b_label,b_common_name,b_scientific_name,b_class,b_order,b_family,b_genus,b_species," +
        `count,lowest_agreeing_level,${RUN_COLUMNS}`,
    );
    const fox = "red fox,Red fox,V. vulpes,Mammalia,Carnivora,Canidae,Vulpes,Vulpes vulpes";
    expect(both).toBe(`${fox},${fox},4,species,${RUN}`);
    expect(one).toBe(`${fox},,,,,,,,,1,,${RUN}`);
  });
});

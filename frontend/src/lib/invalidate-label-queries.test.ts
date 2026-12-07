import { QueryClient, QueryObserver } from "@tanstack/react-query";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  VERIFY_SETTLE_MS,
  invalidateAfterDetectionAction,
  invalidateAfterReferenceChange,
  invalidateAfterVerify,
} from "./invalidate-label-queries";

const PROJECT = "p1";

/** A client with one mounted query per key, each counting its fetches. */
async function clientWith(keys: unknown[][]) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: Infinity } },
  });
  const fetches = new Map<string, number>();
  for (const key of keys) {
    const name = JSON.stringify(key);
    fetches.set(name, 0);
    // A subscribed observer makes the query active, as a mounted
    // component does, so an invalidation refetches it.
    new QueryObserver(client, {
      queryKey: key,
      queryFn: async () => {
        fetches.set(name, (fetches.get(name) ?? 0) + 1);
        return null;
      },
    }).subscribe(() => {});
  }
  await vi.advanceTimersByTimeAsync(0);
  return { client, fetches };
}

describe("invalidateAfterVerify", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  const keys = [
    ["labels-progress", PROJECT],
    ["cohorts", PROJECT],
    ["label-counts", PROJECT, "detection", {}],
    ["statistics", PROJECT],
    ["sequence-filter-options", PROJECT],
    ["sequences", PROJECT],
  ];

  const stale = (client: QueryClient, key: unknown[]) =>
    client.getQueryCache().find({ queryKey: key })!.state.isInvalidated;
  const fetched = (fetches: Map<string, number>, key: unknown[]) =>
    fetches.get(JSON.stringify(key));

  it("refetches what a verify moves once, after the clicks stop", async () => {
    const { client, fetches } = await clientWith(keys);
    invalidateAfterVerify(client, PROJECT, true);
    await vi.advanceTimersByTimeAsync(VERIFY_SETTLE_MS - 1);
    invalidateAfterVerify(client, PROJECT, true);
    await vi.advanceTimersByTimeAsync(VERIFY_SETTLE_MS - 1);
    // Still inside the second click's window: only the first load.
    expect(fetched(fetches, ["labels-progress", PROJECT])).toBe(1);

    await vi.advanceTimersByTimeAsync(1);
    expect(fetched(fetches, ["labels-progress", PROJECT])).toBe(2);
    expect(fetched(fetches, ["cohorts", PROJECT])).toBe(2);
    expect(fetched(fetches, ["label-counts", PROJECT, "detection", {}])).toBe(2);
  });

  it("leaves the species queries alone: a verify adds or removes no species", async () => {
    const { client, fetches } = await clientWith(keys);
    invalidateAfterVerify(client, PROJECT, true);
    await vi.advanceTimersByTimeAsync(VERIFY_SETTLE_MS);
    expect(fetched(fetches, ["sequence-filter-options", PROJECT])).toBe(1);
    expect(fetched(fetches, ["statistics", PROJECT])).toBe(1);
  });

  it("keeps the label counts when the Verified filter is off", async () => {
    const { client, fetches } = await clientWith(keys);
    invalidateAfterVerify(client, PROJECT, false);
    await vi.advanceTimersByTimeAsync(VERIFY_SETTLE_MS);
    expect(fetched(fetches, ["label-counts", PROJECT, "detection", {}])).toBe(1);
    expect(fetched(fetches, ["labels-progress", PROJECT])).toBe(2);
  });

  it("marks the event queries stale without refetching them", async () => {
    const { client, fetches } = await clientWith(keys);
    invalidateAfterVerify(client, PROJECT, true);
    await vi.advanceTimersByTimeAsync(VERIFY_SETTLE_MS);
    expect(stale(client, ["sequence-filter-options", PROJECT])).toBe(true);
    expect(stale(client, ["sequences", PROJECT])).toBe(true);
    expect(fetched(fetches, ["sequence-filter-options", PROJECT])).toBe(1);
    expect(fetched(fetches, ["sequences", PROJECT])).toBe(1);
  });
});

describe("invalidateAfterDetectionAction", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  const keys = [
    ["labels-progress", PROJECT],
    ["cohorts", PROJECT],
    ["label-counts", PROJECT, "file", {}],
    ["statistics", PROJECT],
    ["sequence-filter-options", PROJECT],
    ["sequences", PROJECT],
  ];
  const fetched = (fetches: Map<string, number>, key: unknown[]) =>
    fetches.get(JSON.stringify(key));

  it("a verify waits for the clicks to stop, like the Detections tab", async () => {
    const { client, fetches } = await clientWith(keys);
    invalidateAfterDetectionAction(client, PROJECT, "verify", true);
    invalidateAfterDetectionAction(client, PROJECT, "verify", true);
    await vi.advanceTimersByTimeAsync(0);
    expect(fetched(fetches, ["labels-progress", PROJECT])).toBe(1);

    await vi.advanceTimersByTimeAsync(VERIFY_SETTLE_MS);
    expect(fetched(fetches, ["labels-progress", PROJECT])).toBe(2);
    expect(fetched(fetches, ["label-counts", PROJECT, "file", {}])).toBe(2);
    expect(fetched(fetches, ["sequence-filter-options", PROJECT])).toBe(1);
  });

  it("a change of label refreshes everything that lists labels at once", async () => {
    const { client, fetches } = await clientWith(keys);
    invalidateAfterDetectionAction(client, PROJECT, "change", false);
    await vi.advanceTimersByTimeAsync(0);
    for (const key of keys) expect(fetched(fetches, key)).toBe(2);
  });

  it.each(["change", "verify"] as const)(
    "a %s marks the Files tab's data stale without fetching it",
    async (kind) => {
      const files = [["file", "f1", "cards"], ["labels-files", PROJECT, { skip: 0 }]];
      const { client, fetches } = await clientWith(files);
      invalidateAfterDetectionAction(client, PROJECT, kind, true);
      await vi.advanceTimersByTimeAsync(VERIFY_SETTLE_MS);
      for (const key of files) {
        expect(client.getQueryState(key)?.isInvalidated).toBe(true);
        // Fetched once, when mounted: the tab fetches anew when it opens.
        expect(fetched(fetches, key)).toBe(1);
      }
    },
  );
});

describe("invalidateAfterReferenceChange", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("refetches the reference, the status and every query a box is drawn from", async () => {
    const keys = [
      ["distance-reference", "d1"],
      ["deployment-stats", PROJECT],
      ["file", "f1"],
      ["sequence", "s1"],
      ["sequences", PROJECT],
    ];
    const other = [["distance-reference", "d2"], ["labels-progress", PROJECT]];
    const { client, fetches } = await clientWith([...keys, ...other]);

    invalidateAfterReferenceChange(client, "d1");
    await vi.advanceTimersByTimeAsync(0);

    for (const key of keys) expect(fetches.get(JSON.stringify(key))).toBe(2);
    for (const key of other) expect(fetches.get(JSON.stringify(key))).toBe(1);
  });
});

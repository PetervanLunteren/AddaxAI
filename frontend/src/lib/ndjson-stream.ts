/**
 * Reading a backend answer that comes as newline-delimited JSON: progress
 * events while the work runs, then one result (or one error).
 *
 *   {"type": "progress", ...}
 *   {"type": "result", ...the result's own fields}
 *   {"type": "error", "message": "..."}
 *
 * Uses fetch and a reader rather than the shared `api` helper, which
 * parses the whole body as one JSON value. A request refused before the
 * stream starts throws the same `ApiError` as `api` does, so a caller
 * reads its status and detail the same way.
 */

import { ApiError, errorMessage } from "./api-client";

type StreamEvent<TProgress> =
  | TProgress
  | { type: "result"; [key: string]: unknown }
  | { type: "error"; message: string };

/**
 * Call `onProgress` for each progress event and resolve with the result.
 * Without a `body` the request is a GET, otherwise a POST of it as JSON.
 */
export async function streamNdjson<TResult, TProgress extends { type: "progress" }>(
  url: string,
  body: unknown,
  onProgress: (event: TProgress) => void,
  signal?: AbortSignal,
): Promise<TResult> {
  const init: RequestInit = { method: body === undefined ? "GET" : "POST", signal };
  if (body !== undefined) {
    init.headers = { "Content-Type": "application/json" };
    init.body = JSON.stringify(body);
  }
  const response = await fetch(url, init);

  if (!response.ok) {
    // Reading the body also frees the connection.
    const data = await response.json().catch(() => ({}));
    throw new ApiError(response.status, data.detail, errorMessage(data.detail, response));
  }
  if (!response.body) {
    throw new Error("Response has no body");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let result: TResult | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    // Keep the trailing partial line until the next read fills it.
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      const event = JSON.parse(trimmed) as StreamEvent<TProgress>;
      if (event.type === "progress") {
        onProgress(event as TProgress);
      } else if (event.type === "error") {
        throw new Error((event as { message: string }).message);
      } else if (event.type === "result") {
        const { type: _type, ...rest } = event as { type: "result" };
        result = rest as TResult;
      }
    }
  }

  if (result === null) {
    throw new Error("No result event received");
  }
  return result;
}

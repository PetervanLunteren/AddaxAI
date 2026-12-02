/**
 * API client for AddaxAI backend.
 *
 * Following DEVELOPERS.md principles:
 * - Type hints everywhere
 * - Explicit error handling
 * - No silent failures
 */

import { logger } from "./logger";

/**
 * Base URL for every API call, image, and WebSocket.
 *
 * The fallback is the current origin, not a literal port. In the packaged app
 * the backend serves this SPA, so the origin already IS the backend and the
 * two stay together wherever the port lands. A hardcoded 127.0.0.1:8000 was
 * baked in at build time, so moving the backend off 8000 broke every request.
 *
 * Dev is the other way round, because there Vite serves the SPA and the backend
 * is elsewhere. VITE_API_URL addresses it directly; with no .env the origin is
 * the dev server, which proxies both /api and /ws onward (see vite.config.ts).
 * Keep it absolute: useTaskProgress parses it with `new URL()` to derive the
 * WebSocket URL.
 */
export const API_BASE_URL = import.meta.env.VITE_API_URL || window.location.origin;

/**
 * Error thrown when the API returns a non-2xx response. Preserves the
 * HTTP status and the raw `detail` payload so callers can surface
 * structured error information (e.g., folder-verification mismatches).
 */
export class ApiError extends Error {
  public readonly status: number;
  public readonly detail: unknown;

  constructor(status: number, detail: unknown, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

/** What a refused request says, from the `detail` of its body. */
export function errorMessage(detail: unknown, response: Response): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail.map((e: { msg?: string }) => e.msg || JSON.stringify(e)).join("; ");
  }
  if (
    detail &&
    typeof detail === "object" &&
    "message" in detail &&
    typeof (detail as { message: unknown }).message === "string"
  ) {
    // Structured error (e.g. folder verification failure)
    return (detail as { message: string }).message;
  }
  return `HTTP ${response.status}: ${response.statusText}`;
}

/**
 * Base fetch wrapper with error handling.
 *
 * Crashes (throws) on network errors or non-2xx responses.
 * This is intentional - we want to surface errors immediately.
 */
async function apiFetch<T>(
  endpoint: string,
  options?: RequestInit
): Promise<T> {
  const url = `${API_BASE_URL}${endpoint}`;
  const method = options?.method || "GET";

  logger.info(`API ${method} ${endpoint}`);

  try {
    // Skip Content-Type for FormData (browser sets multipart boundary)
    const isFormData = options?.body instanceof FormData;
    const headers = isFormData
      ? { ...options?.headers }
      : { "Content-Type": "application/json", ...options?.headers };

    const response = await fetch(url, {
      ...options,
      headers,
    });

    // Handle non-2xx responses
    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      const detail = errorData.detail;

      const errorMsg = errorMessage(detail, response);

      // A refusal that names an `error_kind` is an outcome the UI handles
      // (the licence step, for one), not a failure, so it is not an error
      // in the log a user sends in.
      const context = { status: response.status, endpoint };
      if (detail !== null && typeof detail === "object" && "error_kind" in detail) {
        logger.info(`API ${method} ${endpoint} refused: ${errorMsg}`, context);
      } else {
        logger.error(`API ${method} ${endpoint} failed: ${errorMsg}`, context);
      }

      throw new ApiError(response.status, detail, errorMsg);
    }

    // Handle 204 No Content
    if (response.status === 204) {
      logger.info(`API ${method} ${endpoint} → 204 No Content`);
      return undefined as T;
    }

    logger.info(`API ${method} ${endpoint} → ${response.status} OK`);
    return await response.json();
  } catch (error) {
    // Abort errors are expected (tab switches, React Strict Mode) — re-throw silently
    if (error instanceof DOMException && error.name === "AbortError") {
      throw error;
    }

    // Preserve ApiError with its structured detail so callers can surface it.
    if (error instanceof ApiError) {
      throw error;
    }

    // Re-throw with more context
    if (error instanceof Error) {
      // Don't log again if we already logged above
      if (!error.message.includes("HTTP")) {
        logger.error(`API ${method} ${endpoint} error: ${error.message}`, {
          endpoint,
          error: error.message,
        });
      }
      throw new Error(`API request failed: ${error.message}`);
    }
    logger.error(`API ${method} ${endpoint} unknown error`, { endpoint });
    throw error;
  }
}

export const api = {
  /**
   * GET request
   */
  get: <T>(endpoint: string, options?: { signal?: AbortSignal }): Promise<T> => {
    return apiFetch<T>(endpoint, { method: "GET", signal: options?.signal });
  },

  /**
   * POST request
   */
  post: <T>(endpoint: string, data?: unknown, options?: { signal?: AbortSignal }): Promise<T> => {
    return apiFetch<T>(endpoint, {
      method: "POST",
      body: data ? JSON.stringify(data) : undefined,
      signal: options?.signal,
    });
  },

  /**
   * PATCH request
   */
  patch: <T>(endpoint: string, data: unknown): Promise<T> => {
    return apiFetch<T>(endpoint, {
      method: "PATCH",
      body: JSON.stringify(data),
    });
  },

  /**
   * PUT request
   */
  put: <T>(endpoint: string, data: unknown): Promise<T> => {
    return apiFetch<T>(endpoint, {
      method: "PUT",
      body: JSON.stringify(data),
    });
  },

  /**
   * DELETE request
   */
  delete: <T>(endpoint: string): Promise<T> => {
    return apiFetch<T>(endpoint, { method: "DELETE" });
  },

  /**
   * Upload a file via multipart form data
   */
  upload: <T>(endpoint: string, file: File, fieldName = "file"): Promise<T> => {
    const formData = new FormData();
    formData.append(fieldName, file);
    return apiFetch<T>(endpoint, { method: "POST", body: formData });
  },
};

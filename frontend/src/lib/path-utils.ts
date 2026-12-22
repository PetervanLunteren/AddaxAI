/**
 * Frontend path-math helpers used by the bulk-relink dialog, the
 * remember-last-prefix feature in the single-relink dialog, and the
 * deployments / queue / file-detail breadcrumb displays.
 *
 * Paths arrive from the backend in their native form: forward slashes
 * on macOS / Linux, backslashes on Windows. Every helper here treats
 * both separators as equivalent for parsing.
 */

const SEP_RE = /[/\\]/;
const TRAIL_SEP_RE = /[/\\]+$/;

/** Index of the last `/` or `\` in `path`, or -1 if neither is present. */
function lastSepIndex(path: string): number {
  return Math.max(path.lastIndexOf("/"), path.lastIndexOf("\\"));
}

/**
 * Leaf segment of a path, with trailing separators stripped. Returns
 * the empty string when given an empty / null path. Handles both
 * separator styles so it works on Windows paths too.
 */
export function basename(path: string | null | undefined): string {
  if (!path) return "";
  const trimmed = path.replace(TRAIL_SEP_RE, "");
  const i = lastSepIndex(trimmed);
  return i >= 0 ? trimmed.slice(i + 1) : trimmed;
}

/** Split a path into segments, treating `/` and `\` as equivalent. */
export function splitPath(path: string): string[] {
  return path.split(SEP_RE);
}

export interface PathItem {
  id: string;
  folder_path: string;
}

export interface PrefixGroup<T extends PathItem> {
  /** Common prefix all items in this group share. Always ends with "/". */
  prefix: string;
  items: T[];
}

/**
 * Return the leaf (last non-empty path segment) of a path. Trailing
 * separators are ignored. Alias of `basename` kept for callers that
 * already use it.
 */
export function leafName(path: string): string {
  return basename(path);
}

/**
 * Diff two paths at the component level so callers can render the
 * common prefix / suffix in a muted style and highlight the parts
 * that actually differ.
 *
 * Returns arrays of path segments (not joined strings) so the caller
 * can control separator rendering and avoid slash-escaping surprises.
 *
 * Example: diffing
 *   /a/b/project_Kenya/Kifaru Plains
 *   /a/b/project_Kenya/Kifaru Plains2
 * yields prefixParts = ["", "a", "b", "project_Kenya"],
 * oldMidParts = ["Kifaru Plains"], newMidParts = ["Kifaru Plains2"],
 * suffixParts = [].
 */
export function diffPaths(
  oldPath: string,
  newPath: string
): {
  prefixParts: string[];
  oldMidParts: string[];
  newMidParts: string[];
  suffixParts: string[];
} {
  const oldParts = splitPath(oldPath);
  const newParts = splitPath(newPath);

  let p = 0;
  while (
    p < oldParts.length &&
    p < newParts.length &&
    oldParts[p] === newParts[p]
  ) {
    p++;
  }

  let s = 0;
  while (
    p + s < oldParts.length &&
    p + s < newParts.length &&
    oldParts[oldParts.length - 1 - s] === newParts[newParts.length - 1 - s]
  ) {
    s++;
  }

  return {
    prefixParts: oldParts.slice(0, p),
    oldMidParts: oldParts.slice(p, oldParts.length - s),
    newMidParts: newParts.slice(p, newParts.length - s),
    suffixParts: oldParts.slice(oldParts.length - s),
  };
}

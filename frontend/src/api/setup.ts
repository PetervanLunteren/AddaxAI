/**
 * First-run setup wizard API.
 *
 * Backend gates the wizard: until the environment is installed, the rest
 * of the app is unreachable. The wizard installs that environment and
 * downloads the default model weights, which do not ship in the
 * installer.
 *
 * Both calls carry the data type the user picked, because it decides
 * which detector and which environments setup needs, and therefore what
 * "ready" means. Camera trap is the default, so a caller that passes
 * nothing gets the behaviour from before the choice existed.
 */

import { api } from "../lib/api-client";
import type { DataType } from "../lib/data-type";
import type { ProgressStep } from "../lib/progress-text";

export interface SetupStatus {
  ready: boolean;
  models_installed: boolean;
  env_installed: boolean;
  install_in_progress: boolean;
  progress_pct: number;
  /** English. Show it through `progressText`, together with `step`. */
  message: string;
  step: ProgressStep | null;
  error: string | null;
  /**
   * Names a failure the UI can offer a specific remedy for.
   * "tls_revocation": the environment build died because Windows could
   * not check certificate revocation and the user has not already
   * accepted skipping it. "network_blocked": a model download was
   * answered with a web filter's block page. "non_ascii_path": the
   * environment build died because the data folder path holds a
   * character outside ASCII, which micromamba cannot open on Windows.
   * Null for every ordinary failure.
   */
  error_kind: string | null;
  user_data_dir: string;
}

/**
 * A legacy AddaxAI (v5 / v6) install found on this machine, plus the
 * progress of a removal if one is running. Presence and progress share
 * one payload so the dialog needs a single poll.
 */
export interface LegacyInstallStatus {
  found: boolean;
  version: string | null;
  /** Paths the app will delete. */
  removable_paths: string[];
  /** Paths found but needing admin rights, so the user deletes them. */
  manual_paths: string[];
  removal_in_progress: boolean;
  removal_error: string | null;
}

export const setupApi = {
  getStatus: (dataType: DataType) =>
    api.get<SetupStatus>(`/api/setup/status?data_type=${dataType}`),
  installEnv: (dataType: DataType) =>
    api.post<{ status: string }>("/api/setup/install-env", {
      data_type: dataType,
    }),
  /** Wipe and rebuild specific environments (the env-drift "Update now"
   *  button). Same endpoint as installEnv, with force_envs set. The data
   *  type goes along because the same call also installs anything else
   *  that data type is missing. */
  rebuildEnvs: (forceEnvs: string[], dataType: DataType) =>
    api.post<{ status: string }>("/api/setup/install-env", {
      force_envs: forceEnvs,
      data_type: dataType,
    }),

  /**
   * Record that the user accepts building environments without a
   * certificate revocation check. Writes a marker file the backend reads
   * on every build, so one click covers the wizard, the drift rebuild
   * and model preparation alike. Starts nothing: the caller retries its
   * own build afterwards.
   */
  allowNoRevocationCheck: () =>
    api.post<{ status: string; marker_path: string }>(
      "/api/setup/allow-no-revocation-check",
      {},
    ),

  getLegacyInstall: () =>
    api.get<LegacyInstallStatus>("/api/setup/legacy-install"),
  removeLegacyInstall: () =>
    api.post<{ status: string }>("/api/setup/legacy-install/remove", {}),
};

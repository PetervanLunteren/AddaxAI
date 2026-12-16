/**
 * TypeScript declarations for Electron APIs exposed via preload script
 */

import type { RateUnit } from "../lib/trap-night-rate";

export interface ElectronAPI {
  /**
   * Host OS as reported by Node's `process.platform`. Synchronous —
   * set at preload time. Renderer-side platform gates read this without
   * an IPC round-trip.
   */
  platform: NodeJS.Platform;
  selectFolder: (opts?: {
    title?: string;
    defaultPath?: string;
  }) => Promise<string | null>;
  /**
   * Open a single-file picker. `filters` is the standard Electron
   * file-filter shape; the dialog rejects extensions not listed.
   * `defaultPath` is where the picker opens. Returns the chosen
   * absolute path, or null when the user cancels.
   */
  openFile: (opts?: {
    title?: string;
    filters?: { name: string; extensions: string[] }[];
    defaultPath?: string;
  }) => Promise<string | null>;
  showItemInFolder: (filePath: string) => Promise<void>;
  /**
   * Open a folder in the system file manager. Folders only. Returns an
   * error string on failure, empty string on success.
   */
  openPath: (targetPath: string) => Promise<string>;
  /**
   * Quit the app cleanly. Used by the Reset flow after wipe completes
   * so the next launch starts from a fresh state.
   */
  quitApp: () => Promise<void>;
  /**
   * Relaunch the app: exit and immediately start a fresh process.
   * Used by Restore-from-backup so the user does not have to reopen
   * the app manually after the DB swap.
   */
  relaunchApp: () => Promise<void>;
  /**
   * Runtime app version, e.g. "0.2.0-beta.1". Stamped into the bundle
   * by the release workflow.
   */
  getVersion: () => Promise<string>;
  isElectron: () => boolean;
  /**
   * Subscribe to download completions (files the main process auto-saved
   * to the Downloads folder). Returns an unsubscribe function.
   */
  onDownloadComplete: (
    callback: (info: {
      filename: string;
      path: string;
      success: boolean;
    }) => void,
  ) => () => void;
  /**
   * Resolve the absolute filesystem path of a `File` produced by a
   * drag-and-drop event. Wraps Electron's `webUtils.getPathForFile()`.
   */
  getDroppedFolderPath: (file: File) => string;
  /**
   * Subscribe to native application-menu commands. Returns an unsubscribe
   * function. The id matches the menu item clicked (e.g. "about",
   * "backup", "species-scientific").
   */
  onMenuCommand: (callback: (id: string) => void) => () => void;
  /**
   * Report the language the page is shown in, so the menu and the native
   * dialogs follow it. Send it before the other menu states.
   */
  setMenuLanguage?: (language: string) => void;
  /**
   * Report the active species-name mode so the View → Species names radio
   * shows the correct checkmark. One-way; localStorage remains the source
   * of truth.
   */
  setSpeciesNameMenuMode: (mode: "common" | "scientific") => void;
  /**
   * Report the stored theme preference so the View → Theme radio shows
   * the correct checkmark and the main process can sync nativeTheme.
   * One-way; localStorage remains the source of truth.
   */
  setThemeMenuMode?: (mode: "system" | "light" | "dark") => void;
  /**
   * Report the active data type so the View → Data type radio shows the
   * correct checkmark. One-way, like the species-name mode above.
   */
  setDataTypeMenuMode: (dataType: "camera_trap" | "underwater") => void;
  /**
   * Report the stored rate unit so the View → Rate unit radio shows the
   * correct checkmark. One-way, like the species-name mode above.
   */
  setRateUnitMenuMode?: (unit: RateUnit) => void;
  /**
   * Report whether first-run setup has finished so the setup-only menu
   * items (Home, backup/restore, backups folder, species names) are
   * disabled during the wizard and enabled afterward.
   */
  setMenuSetupReady: (ready: boolean) => void;
}

declare global {
  interface Window {
    electronAPI?: ElectronAPI;
  }
}

export {};

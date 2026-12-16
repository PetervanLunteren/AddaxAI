/**
 * Headless bridge between the native Electron application menu and the
 * React app. The menu is built in the Electron main process; renderer-backed
 * items send a string command over the "menu:command" channel and this
 * component runs the matching action (navigation, one of the app dialogs, a
 * folder-open, the diagnostic export, or the species-name toggle).
 *
 * This is the successor to the old AppHamburger dropdown: same actions, same
 * dialogs, no button UI. It renders nothing except the dialogs it owns.
 * Mounted once at the app root (next to DownloadCompleteToasts in App.tsx),
 * inside the router and query provider so navigation and queries work.
 *
 * Menu commands only arrive in Electron, where window.electronAPI is defined.
 * The one exception is the legacy-install prompt, which opens by itself when
 * an old AddaxAI is found, and so also fires in the browser dev server.
 */

import { t } from "i18next";
import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { toast } from "sonner";
import { setupApi } from "../../api/setup";
import { setDataType, useDataType } from "../../lib/data-type";
import { backupApi } from "../../api/backup";
import { useLatestRelease } from "../../hooks/useLatestRelease";
import { formatVersion, parseVersion } from "../../lib/version";
import { exportDiagnosticReport } from "../../lib/diagnostic-export";
import { currentLanguage, switchLanguage } from "../../lib/i18n";
import { LANGUAGES } from "../../lib/languages";
import { getSpeciesNameMode, setSpeciesNameMode } from "../../lib/species-name-mode";
import { getRateUnit, isRateUnit, setRateUnit } from "../../lib/trap-night-rate";
import { useTheme } from "../../lib/theme";
import { ResetAppDialog } from "../diagnostics/ResetAppDialog";
import { BackupNowDialog } from "../diagnostics/BackupNowDialog";
import { RestoreBackupDialog } from "../diagnostics/RestoreBackupDialog";
import { CheckForUpdatesDialog } from "../diagnostics/CheckForUpdatesDialog";
import { RemoveLegacyDialog } from "../diagnostics/RemoveLegacyDialog";

type DialogId = "reset" | "updates" | "backup" | "restore" | "legacy" | null;

const FALLBACK_VERSION = "(dev)";

// Set when the user ticks "don't ask me again" in the legacy-install
// prompt. A UI preference, so it lives with the other one in
// localStorage rather than becoming another marker file in ~/AddaxAI.
const LEGACY_PROMPT_DISMISSED = "addaxai.legacy-prompt-dismissed";

// The release version whose update toast the user has already closed.
// Stores the version rather than a boolean so dismissing 7.0.5 says
// nothing about 7.0.6: someone who cannot install updates on a managed
// machine is not nagged every launch, and everybody still hears about
// the next release.
const UPDATE_TOAST_DISMISSED_VERSION = "addaxai.update-toast-dismissed-version";

const UPDATE_TOAST_ID = "update-available";

export function MenuCommands() {
  const navigate = useNavigate();
  const { setTheme } = useTheme();
  const [dialog, setDialog] = useState<DialogId>(null);
  const [version, setVersion] = useState<string>(FALLBACK_VERSION);
  const [legacyDismissed, setLegacyDismissed] = useState(
    () => localStorage.getItem(LEGACY_PROMPT_DISMISSED) === "true",
  );

  const dataType = useDataType();

  // Cached once; "Open user data folder" needs an absolute path that
  // varies per OS.
  const { data: setupStatus } = useQuery({
    queryKey: ["setup-status", dataType],
    queryFn: () => setupApi.getStatus(dataType),
    staleTime: Infinity,
  });

  // App version for the Check-for-updates dialog.
  useEffect(() => {
    window.electronAPI
      ?.getVersion?.()
      .then(setVersion)
      .catch(() => setVersion(t("menu.versionUnknown", "(unknown)")));
  }, []);

  // Dev-only: these dialogs are normally opened from the Electron native
  // menu, which doesn't exist in the browser dev server. Open one straight
  // from the URL hash so it can be previewed on localhost, e.g.
  // http://localhost:5173/#restore (also #backup, #reset, #updates,
  // #legacy, #theme-system / #theme-light / #theme-dark, and #language-nl
  // for any language).
  // Tree-shaken out of production builds (import.meta.env.DEV is false).
  useEffect(() => {
    if (!import.meta.env.DEV) return;
    const openFromHash = () => {
      const h = window.location.hash.replace("#", "");
      if (
        h === "restore" ||
        h === "backup" ||
        h === "reset" ||
        h === "updates" ||
        h === "legacy"
      ) {
        setDialog(h as DialogId);
      }
      if (h === "theme-system" || h === "theme-light" || h === "theme-dark") {
        setTheme(h.replace("theme-", "") as "system" | "light" | "dark");
      }
      const language = h.replace("language-", "");
      // Not the current one: a switch reloads, and the hash is still there.
      if (h !== language && language in LANGUAGES && language !== currentLanguage()) {
        switchLanguage(language);
      }
    };
    openFromHash();
    window.addEventListener("hashchange", openFromHash);
    return () => window.removeEventListener("hashchange", openFromHash);
  }, [setTheme]);

  // Legacy AddaxAI 6 still on the machine? Ask once per launch, unless
  // the user ticked "don't ask me again". Gated on setup being ready so
  // it never lands on top of the first-run wizard. The scan is a couple
  // of exists() calls, so running it every launch costs nothing.
  const { data: legacy } = useQuery({
    queryKey: ["legacy-install"],
    queryFn: setupApi.getLegacyInstall,
    enabled: Boolean(setupStatus?.ready) && !legacyDismissed,
    staleTime: Infinity,
  });

  // A ref rather than dependency identity, so a background refetch can
  // never pop the dialog back up after the user closed it.
  const legacyPromptShown = useRef(false);

  useEffect(() => {
    if (legacyPromptShown.current || legacyDismissed || !legacy?.found) return;
    legacyPromptShown.current = true;
    setDialog("legacy");
  }, [legacy?.found, legacyDismissed]);

  // Check for a newer release once per launch. Until this existed the
  // only way to find out was the Help menu item, so nobody ever did:
  // installs sat two releases behind while a fixed bug was still biting
  // them. One request per launch is not polling, so GitHub's
  // unauthenticated rate limit is not a concern.
  //
  // Gated on setup being ready for the same reason as the legacy prompt
  // (never on top of the first-run wizard), and on the version parsing,
  // which skips the browser dev server where it is "(dev)" and any
  // build whose getVersion() failed. Failure and being up to date are
  // both silent: neither is news.
  const versionIsReal = parseVersion(version) !== null;
  const { latest, updateAvailable } = useLatestRelease(
    version,
    Boolean(setupStatus?.ready) && versionIsReal,
  );

  // A ref for the same reason as legacyPromptShown: a background
  // refetch must not resurrect a toast the user just closed.
  const updateToastShown = useRef(false);

  useEffect(() => {
    if (updateToastShown.current || !updateAvailable || !latest) return;
    if (localStorage.getItem(UPDATE_TOAST_DISMISSED_VERSION) === latest) return;
    updateToastShown.current = true;

    // A toast rather than the dialog: an update is worth mentioning, not
    // worth blocking the app on. Closing it is the dismissal, so it
    // never expires on its own; an update the user blinked past would
    // otherwise be gone until the next release.
    const remember = () =>
      localStorage.setItem(UPDATE_TOAST_DISMISSED_VERSION, latest);

    toast.info(t("updates.app.available", "AddaxAI {{version}} is available", { version: formatVersion(latest) }), {
      id: UPDATE_TOAST_ID,
      description: t("updates.app.running", "You are running {{version}}.", { version: formatVersion(version) }),
      duration: Infinity,
      onDismiss: remember,
      action: {
        label: t("common.details", "Details"),
        onClick: () => {
          remember();
          toast.dismiss(UPDATE_TOAST_ID);
          setDialog("updates");
        },
      },
    });
  }, [updateAvailable, latest, version]);

  // The language goes first: a new one rebuilds the menu, which resets the
  // states below. Then the stored species-name mode for its radio. Sent on mount;
  // a change reloads the page, so the next mount re-syncs the checkmark.
  useEffect(() => {
    window.electronAPI?.setMenuLanguage?.(currentLanguage());
    window.electronAPI?.setSpeciesNameMenuMode?.(getSpeciesNameMode());
    window.electronAPI?.setRateUnitMenuMode?.(getRateUnit());
  }, []);

  // Same for the data type, except this one re-sends on change: the
  // setup screen can change it without reloading the page.
  useEffect(() => {
    window.electronAPI?.setDataTypeMenuMode?.(dataType);
  }, [dataType]);

  // Gate the setup-only menu items on the wizard finishing. The query
  // shares its cache key with SetupGate (which polls), so `ready` flips to
  // true once setup completes and this re-runs to enable the items.
  useEffect(() => {
    window.electronAPI?.setMenuSetupReady?.(Boolean(setupStatus?.ready));
  }, [setupStatus?.ready]);

  // Dispatch menu commands. Re-subscribes when setupStatus loads so the
  // folder-open handler has the resolved path.
  useEffect(() => {
    const api = window.electronAPI;
    if (!api?.onMenuCommand) return;

    const openUserDataFolder = async () => {
      if (!setupStatus?.user_data_dir) {
        toast.error(t("menu.userDataUnknown", "User data path is unknown."));
        return;
      }
      const err = await api.openPath(setupStatus.user_data_dir);
      if (err) toast.error(t("common.openFolderFailed", "Could not open folder: {{reason}}", { reason: err }));
    };

    const openBackupsFolder = async () => {
      try {
        const { path } = await backupApi.getDir();
        const err = await api.openPath(path);
        if (err) toast.error(t("common.openFolderFailed", "Could not open folder: {{reason}}", { reason: err }));
      } catch (err) {
        toast.error(t("menu.backupsFailed", "Could not locate backups folder: {{reason}}", {
            reason: (err as Error).message,
          }));
      }
    };

    return api.onMenuCommand((id) => {
      // View -> Language: one id per language, "language-<code>". Reloads.
      const language = id.replace(/^language-/, "");
      if (id !== language && language in LANGUAGES) {
        switchLanguage(language);
        return;
      }
      // View -> Rate unit: one id per unit, "rate-unit-<unit>". Reloads,
      // like species names.
      const unit = id.replace(/^rate-unit-/, "");
      if (id !== unit && isRateUnit(unit)) {
        setRateUnit(unit);
        return;
      }
      switch (id) {
        case "nav-home":
          navigate("/");
          break;
        case "new-project":
          // ?new=1 tells ProjectsPage to open the create dialog on arrival.
          navigate("/projects?new=1");
          break;
        case "new-folder-run":
          navigate("/folder-runs/new");
          break;
        case "import-package":
          // Same route as new-project: ProjectsPage owns the dialog.
          navigate("/projects?import=1");
          break;
        case "about":
          navigate("/about");
          break;
        case "check-updates":
          setDialog("updates");
          break;
        case "backup":
          setDialog("backup");
          break;
        case "restore":
          setDialog("restore");
          break;
        case "reset":
          setDialog("reset");
          break;
        case "remove-legacy":
          setDialog("legacy");
          break;
        case "open-user-data":
          void openUserDataFolder();
          break;
        case "open-backups":
          void openBackupsFolder();
          break;
        case "export-diagnostic":
          void exportDiagnosticReport();
          break;
        case "species-common":
          setSpeciesNameMode("common");
          break;
        case "species-scientific":
          setSpeciesNameMode("scientific");
          break;
        // Unlike species names, a theme change never reloads: the
        // provider re-renders the app in place.
        case "theme-system":
          setTheme("system");
          break;
        case "theme-light":
          setTheme("light");
          break;
        case "theme-dark":
          setTheme("dark");
          break;
        // Reload: every model list on screen is filtered on this, and
        // the setup status is cached per data type.
        case "data-type-camera-trap":
          setDataType("camera_trap", { reload: true });
          break;
        case "data-type-underwater":
          setDataType("underwater", { reload: true });
          break;
      }
    });
  }, [navigate, setupStatus, setTheme]);

  return (
    <>
      <ResetAppDialog
        open={dialog === "reset"}
        onOpenChange={(o) => setDialog(o ? "reset" : null)}
      />
      <BackupNowDialog
        open={dialog === "backup"}
        onOpenChange={(o) => setDialog(o ? "backup" : null)}
      />
      <RestoreBackupDialog
        open={dialog === "restore"}
        onOpenChange={(o) => setDialog(o ? "restore" : null)}
      />
      <CheckForUpdatesDialog
        open={dialog === "updates"}
        onOpenChange={(o) => setDialog(o ? "updates" : null)}
        currentVersion={version}
      />
      <RemoveLegacyDialog
        open={dialog === "legacy"}
        onOpenChange={(o) => setDialog(o ? "legacy" : null)}
        dontAskAgain={legacyDismissed}
        onDontAskAgainChange={(value) => {
          localStorage.setItem(LEGACY_PROMPT_DISMISSED, String(value));
          setLegacyDismissed(value);
        }}
      />
    </>
  );
}

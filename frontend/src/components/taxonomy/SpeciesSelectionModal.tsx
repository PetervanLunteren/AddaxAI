/**
 * Species Selection Modal
 *
 * Modal dialog containing the SpeciesSelector tree for excluding species.
 * Opened from LabelSelectionField when the user wants to refine the included
 * labels by hand. Uses a working-copy pattern: changes are only applied on
 * "Apply". The country/geofence filter lives in LabelSelectionField, not here.
 *
 * Save / Load: the current selection can be written to a small JSON file the
 * user names and manages themselves (so they can keep one per region and share
 * it with colleagues), and loaded back later. The file stores the *included*
 * species (human-readable) plus the model id; loading converts back to the
 * internal exclusion set against the current model, so a species the file
 * doesn't mention becomes excluded and any label the current model lacks is
 * ignored. No preset store, no database — the files are the user's to own.
 */

import { t } from "i18next";
import { useState, useCallback, useEffect, useRef } from "react";
import { toast } from "sonner";
import { SpeciesSelector } from "./SpeciesSelector";
import { Button } from "../ui/button";
import { downloadTextFile } from "../../lib/download";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "../ui/dialog";

/** Marker + version so a loaded file is recognisably ours. */
const FILE_MARKER = "addaxai_species_selection";

interface SpeciesSelectionFile {
  [FILE_MARKER]: number;
  model_id: string;
  included: string[];
}

interface SpeciesSelectionModalProps {
  modelId: string;
  excludedClasses: string[];
  /** Every label name in the current model taxonomy. Needed to convert
   *  between the internal exclusion set and the included list stored in the
   *  file. */
  allClasses: string[];
  onExclusionChange: (classes: string[]) => void;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

export function SpeciesSelectionModal({
  modelId,
  excludedClasses,
  allClasses,
  onExclusionChange,
  open,
  onOpenChange,
}: SpeciesSelectionModalProps) {
  const [workingExcluded, setWorkingExcluded] = useState<string[]>([]);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Re-initialize the working copy each time the modal opens.
  useEffect(() => {
    if (open) {
      setWorkingExcluded(excludedClasses);
    }
  }, [open]); // eslint-disable-line react-hooks/exhaustive-deps

  const handleApply = useCallback(() => {
    onExclusionChange(workingExcluded);
    onOpenChange(false);
  }, [workingExcluded, onExclusionChange, onOpenChange]);

  const handleCancel = useCallback(() => {
    onOpenChange(false);
  }, [onOpenChange]);

  // Save the on-screen selection as included species (minus stale exclusions
  // not in the current model).
  const handleSave = useCallback(() => {
    const excludedSet = new Set(workingExcluded);
    const included = allClasses.filter((c) => !excludedSet.has(c));
    const payload: SpeciesSelectionFile = {
      [FILE_MARKER]: 1,
      model_id: modelId,
      included,
    };
    const safeModel = modelId.replace(/[^A-Za-z0-9._-]+/g, "_") || "model";
    downloadTextFile(
      `addaxai-species-${safeModel}.json`,
      JSON.stringify(payload, null, 2),
    );
  }, [workingExcluded, allClasses, modelId]);

  const applyLoadedFile = useCallback(
    (text: string) => {
      let parsed: unknown;
      try {
        parsed = JSON.parse(text);
      } catch {
        toast.error(t("taxonomy.modal.invalidFile", "That file is not a valid species selection"));
        return;
      }
      const included =
        parsed &&
        typeof parsed === "object" &&
        Array.isArray((parsed as SpeciesSelectionFile).included)
          ? (parsed as SpeciesSelectionFile).included
          : null;
      if (!included) {
        toast.error(t("taxonomy.modal.invalidFile", "That file is not a valid species selection"));
        return;
      }
      const includedSet = new Set(included);
      const overlap = allClasses.filter((c) => includedSet.has(c));
      if (overlap.length === 0) {
        const savedFor = (parsed as SpeciesSelectionFile).model_id;
        toast.error(t("taxonomy.modal.noMatch", "No matching species for this model"), {
          description: savedFor
            ? t("taxonomy.modal.savedFor", "The file was saved for {{model}}.", { model: savedFor })
            : undefined,
        });
        return;
      }
      // Anything the file doesn't include becomes excluded for this model.
      setWorkingExcluded(allClasses.filter((c) => !includedSet.has(c)));

      const savedFor = (parsed as SpeciesSelectionFile).model_id;
      if (savedFor && savedFor !== modelId) {
        toast.warning(t("taxonomy.modal.otherModel", "Selection was saved for a different model"), {
          description: t("taxonomy.modal.kept", {
            count: overlap.length,
            defaultValue_one: "Kept the {{count}} species this model has; the rest are excluded.",
            defaultValue_other: "Kept the {{count}} species this model has; the rest are excluded.",
          }),
        });
      } else {
        toast.success(t("taxonomy.modal.loaded", {
          count: overlap.length,
          defaultValue_one: "Loaded {{count}} species",
          defaultValue_other: "Loaded {{count}} species",
        }));
      }
    },
    [allClasses, modelId],
  );

  const handleFileChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      // Reset immediately so re-selecting the same file fires change again.
      e.target.value = "";
      if (!file) return;
      file
        .text()
        .then(applyLoadedFile)
        .catch(() => toast.error(t("taxonomy.modal.unreadable", "Could not read that file")));
    },
    [applyLoadedFile],
  );

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-4xl h-[85vh] overflow-hidden flex flex-col">
        <DialogHeader>
          <DialogTitle>{t("taxonomy.modal.title", "Species at your site")}</DialogTitle>
          {/* True whichever way taxonomic rollup is set, because this dialog
              does not know that setting and one sentence beats plumbing the
              flag through four callers. Saying only the rollup half promised
              a substitute that rollup alone delivers: a user who unticked the
              sex classes of his model, with rollup off, got his moose back
              at 1.6% instead of 99%, which his own confidence filter then
              hid, and read the app as broken (measured on his photos,
              2026-09-08). */}
          <DialogDescription>
            {t("taxonomy.modal.description", "This sets which species the AI can identify. If it finds one you didn't select, taxonomic rollup reports the nearest broader group you kept instead, for example its family. With rollup off it falls back to your next best species, usually with a very low score.")}
          </DialogDescription>
        </DialogHeader>

        <div className="flex-1 min-h-0">
          <SpeciesSelector
            modelId={modelId}
            excludedClasses={workingExcluded}
            onExclusionChange={setWorkingExcluded}
            fillHeight
          />
        </div>

        <DialogFooter>
          <input
            ref={fileInputRef}
            type="file"
            accept="application/json,.json"
            className="hidden"
            onChange={handleFileChange}
          />
          <Button
            variant="outline"
            className="mr-auto"
            onClick={handleSave}
          >
            {t("taxonomy.modal.save", "Save selection")}
          </Button>
          <Button
            variant="outline"
            onClick={() => fileInputRef.current?.click()}
          >
            {t("taxonomy.modal.load", "Load selection")}
          </Button>
          <Button variant="outline" onClick={handleCancel}>
            {t("common.cancel", "Cancel")}
          </Button>
          <Button onClick={handleApply}>{t("taxonomy.modal.apply", "Apply")}</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

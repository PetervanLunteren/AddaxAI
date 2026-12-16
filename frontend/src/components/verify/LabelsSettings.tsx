/**
 * Labels view-options popover.
 *
 * Renders its own toolbar icon trigger (SlidersHorizontal, the one icon
 * for view controls everywhere) so it sits inline
 * with the other utility icons in the verify toolbar. Hosts the
 * tile-size segmented control. The value is persisted to localStorage by
 * the parent (see LabelsTab's persistSetting helper).
 */

import { t } from "i18next";
import { SlidersHorizontal } from "lucide-react";

import { Popover, PopoverContent, PopoverTrigger } from "../ui/popover";
import { VERIFY_TOOLBAR_ICON_CLASS } from "./VerifyToolbar";
import type { TileSize } from "./CropGrid";
import { TileSizeToggle } from "./TileSizeToggle";
import { ImageAdjustRows } from "./ViewControls";

interface LabelsSettingsProps {
  tileSize: TileSize;
  onTileSizeChange: (v: TileSize) => void;
}

export function LabelsSettings({
  tileSize,
  onTileSizeChange,
}: LabelsSettingsProps) {
  return (
    <Popover>
      <PopoverTrigger asChild>
        <button
          type="button"
          title={t("labels.settings.title", "View options")}
          aria-label={t("labels.settings.title", "View options")}
          className={VERIFY_TOOLBAR_ICON_CLASS}
        >
          <SlidersHorizontal className="h-4 w-4" />
        </button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-72">
        <div className="space-y-1.5">
          <p className="text-sm">{t("labels.settings.tileSize", "Tile size")}</p>
          <TileSizeToggle value={tileSize} onChange={onTileSizeChange} />
        </div>
        {/* Shared brightness/contrast (viewer-tools store), for dark
            night images. The modals' tool rail shows the same values. */}
        <div className="border-t mt-3 pt-3 space-y-3">
          <ImageAdjustRows />
        </div>
      </PopoverContent>
    </Popover>
  );
}

/**
 * One-time welcome popover shown on first visit to the Labels tab.
 * Introduces the labels workflow and mentions the help button.
 */

import { t } from "i18next";
import { CircleHelp, ExternalLink } from "lucide-react";
import { Trans } from "react-i18next";
import { Button } from "../ui/button";
import { MODAL_OVERLAY_CLASS } from "../ui/overlay";
import { cn } from "../../lib/utils";

const GUIDE_URL = "https://docs.addaxai.com/docs/guides/check-labels/";

interface LabelsWelcomePopoverProps {
  open: boolean;
  onDismiss: () => void;
}

export function LabelsWelcomePopover({ open, onDismiss }: LabelsWelcomePopoverProps) {
  if (!open) return null;

  return (
    <div className={cn(MODAL_OVERLAY_CLASS, "flex items-center justify-center")}>
      <div className="bg-card rounded-lg shadow-xl max-w-md mx-4 p-6 space-y-4">
        <h2 className="text-lg font-semibold">{t("labels.welcome.title", "Check the AI's labels")}</h2>
        <div className="space-y-3 text-sm text-muted-foreground">
          <p>
            {t("labels.welcome.intro", "The AI already labelled every detection. Here you can check those labels and fix any that are wrong. It is optional, but the AI makes mistakes, so a quick pass makes your data more reliable.")}
          </p>
          <p>
            {t("labels.welcome.tiles", "Each tile is one detection. Sort by similarity puts look-alikes next to each other, so wrong labels stand out. Click a tile to select it, shift-click another for the range between, then verify or relabel the whole selection. Double-click a tile to open it.")}
          </p>
          <p>
            <Trans
              i18nKey="labels.welcome.guide"
              defaults="Click <icon/> in the toolbar any time to open the full guide."
              components={{ icon: <CircleHelp className="inline h-3.5 w-3.5 align-text-bottom" /> }}
            />
          </p>
        </div>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <a
            href={GUIDE_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="text-sm text-primary underline hover:opacity-80 inline-flex items-center gap-1"
          >
            {t("labels.welcome.video", "Watch the video tutorial")}
            <ExternalLink className="h-3 w-3" />
          </a>
          <Button onClick={onDismiss}>{t("labels.welcome.gotIt", "Got it")}</Button>
        </div>
      </div>
    </div>
  );
}

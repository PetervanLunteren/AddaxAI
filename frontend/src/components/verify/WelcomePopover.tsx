/**
 * One-time welcome popover shown on first visit to the sequence detail modal.
 * Introduces the verification workflow and mentions keyboard shortcuts.
 */

import { t } from "i18next";
import { Trans } from "react-i18next";
import { CircleHelp, ExternalLink } from "lucide-react";
import { Button } from "../ui/button";
import { MODAL_OVERLAY_CLASS } from "../ui/overlay";
import { cn } from "../../lib/utils";

const GUIDE_URL = "https://docs.addaxai.com/docs/guides/confirm-counts/";

interface WelcomePopoverProps {
  open: boolean;
  onDismiss: () => void;
}

export function WelcomePopover({ open, onDismiss }: WelcomePopoverProps) {
  if (!open) return null;

  return (
    <div className={cn(MODAL_OVERLAY_CLASS, "flex items-center justify-center")}>
      <div className="bg-card rounded-lg shadow-xl max-w-md mx-4 p-6 space-y-4">
        <h2 className="text-lg font-semibold">{t("sequence.welcome.title", "Check the AI's counts")}</h2>
        <div className="space-y-3 text-sm text-muted-foreground">
          <p>
            {t("sequence.welcome.intro", "The AI already counted the species in each sequence. Here you can check those counts and confirm them. It is optional, but the AI makes mistakes, so confirming the important ones makes your data more reliable.")}
          </p>
          <p>
            {t("sequence.welcome.card", "A sequence groups files captured close together in time. Each card opens to the moment the most animals are visible, so you can check the species and count in one look. The strip below is the rest of the sequence; for a video it shows frames across the clip. Click any to inspect.")}
          </p>
          <p>
            <Trans
              i18nKey="sequence.welcome.keys"
              defaults="Press <key>Enter</key> to confirm and jump to the next unconfirmed sequence. Click <help/> in the toolbar any time to open the full guide."
              components={{
                key: <code className="bg-muted px-1 py-0.5 rounded text-xs" />,
                help: <CircleHelp className="inline h-3.5 w-3.5 align-text-bottom" />,
              }}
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
            {t("sequence.welcome.video", "Watch the video tutorial")}
            <ExternalLink className="h-3 w-3" />
          </a>
          <Button onClick={onDismiss}>{t("sequence.welcome.dismiss", "Got it")}</Button>
        </div>
      </div>
    </div>
  );
}

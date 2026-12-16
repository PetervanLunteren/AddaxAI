/**
 * The one brake before a sign-off nobody has looked at in full: the
 * Files viewer's "Verify all" on a clip, and the grid's Verify when the
 * selected tiles hold a clip. A photo needs none, one glance covers
 * every box; a clip of 2,289 tracks seen through one frame of 17 does
 * (2026-11-03). Numbers in, so the dialog says what one click commits
 * to and nothing else. A plain confirm, not the type-to-confirm gate an
 * irreversible change gets: Unverify clears the whole clip's checks in
 * one click, the person's own included, which the text says. The
 * dialog opens with Cancel focused (the alert dialog's default), so the
 * Enter a person was already leaning on closes it and verifies nothing;
 * the sign-off takes a deliberate Tab or click.
 */

import { t } from "i18next";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "../ui/alert-dialog";
import { formatNumber } from "../../lib/numbers";

export function SignOffDialog({
  open,
  onOpenChange,
  clips,
  detections,
  unchecked,
  onConfirm,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  clips: number;
  detections: number;
  unchecked: number;
  onConfirm: () => void;
}) {
  return (
    <AlertDialog open={open} onOpenChange={onOpenChange}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{t("files.signOff.title", "Mark every detection correct?")}</AlertDialogTitle>
          <AlertDialogDescription>
            {clips === 1
              ? t("files.signOff.oneClip", {
                  count: detections,
                  number: formatNumber(detections),
                  unchecked: formatNumber(unchecked),
                  defaultValue_one:
                    "This clip holds {{number}} detection, {{unchecked}} of them still unchecked.",
                  defaultValue_other:
                    "This clip holds {{number}} detections, {{unchecked}} of them still unchecked.",
                })
              : t("files.signOff.manyClips", {
                  count: detections,
                  clips: formatNumber(clips),
                  number: formatNumber(detections),
                  unchecked: formatNumber(unchecked),
                  defaultValue_one:
                    "These {{clips}} clips hold {{number}} detection, {{unchecked}} of them still unchecked.",
                  defaultValue_other:
                    "These {{clips}} clips hold {{number}} detections, {{unchecked}} of them still unchecked.",
                })}{" "}
            {t(
              "files.signOff.description",
              "One click marks them all correct with the label the AI gave, as if you had looked at each one. Unverify undoes it for the whole clip: every detection is unchecked again, the ones you checked yourself too, and you start the clip over.",
            )}
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>{t("common.cancel", "Cancel")}</AlertDialogCancel>
          <AlertDialogAction onClick={onConfirm}>{t("files.signOff.confirm", "Mark them all correct")}</AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}

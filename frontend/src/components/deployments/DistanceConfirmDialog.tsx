/**
 * The question asked every time before the reference points of a
 * deployment open: is it one camera at one position? A reference only
 * holds for that, and the app cannot tell, so the user is asked.
 */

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

interface DistanceConfirmDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onContinue: () => void;
  /** Opens the split dialog; omitted when the deployment cannot be split. */
  onSplit?: () => void;
}

export function DistanceConfirmDialog({
  open,
  onOpenChange,
  onContinue,
  onSplit,
}: DistanceConfirmDialogProps) {
  return (
    <AlertDialog open={open} onOpenChange={onOpenChange}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>One camera at one position</AlertDialogTitle>
          <AlertDialogDescription>
            Distance estimation only works when this deployment is one camera at one
            position. If it holds several cameras, or the camera was moved, the
            distances will be wrong.{" "}
            {onSplit ? (
              <button
                type="button"
                className="text-primary-ink underline underline-offset-4"
                onClick={onSplit}
              >
                Split the deployment first.
              </button>
            ) : (
              "Split the deployment first."
            )}
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>Cancel</AlertDialogCancel>
          <AlertDialogAction onClick={onContinue}>Continue</AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}

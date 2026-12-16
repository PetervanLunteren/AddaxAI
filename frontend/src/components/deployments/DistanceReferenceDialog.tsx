/**
 * The reference points of a deployment, for distance estimation, in four
 * steps.
 *
 * 1. Camera: is this one camera at one position? The app cannot tell, so
 *    it shows pictures spread over the whole deployment and asks.
 * 2. Reference image: the empty picture of the scene every other picture
 *    is compared with. The step opens on the saved one, or on the one the
 *    app proposes, and the picture on screen when the step is left becomes
 *    the reference image. Never chosen silently: every distance depends on
 *    it. Replacing a saved one is warned about on the last step, before
 *    Save, where it takes effect.
 * 3. Points: spots at a known distance, each on its own picture.
 * 4. Check and save: the depth model fits the points. It starts by itself
 *    when the points or the reference image changed. The fit is judged
 *    here, so it is saved here.
 *
 * Every step has the same seven parts in the same places, so nothing moves
 * from step to step: the header (what this is, for which deployment), the
 * step bar, the step's heading with one sentence, the media (pictures of
 * the deployment, or one picture with its browsing), the panel of cards on
 * the right (what the state is, then what can be done), one message under
 * the cards, and the footer with Back on the left and the one main action
 * on the right, with an outline alternative next to it where a step has
 * one (split in step 1, save and next in step 4). The frame follows the folder run, the picture and its
 * panel follow the Labels viewers.
 *
 * The steps can be clicked in any order, because the work goes back and
 * forth: a weak fit sends the user back to the points. A new reference
 * opens on step 1, a saved one on step 4.
 *
 * Save stores the points with the fit of the Check, so it is only offered
 * after a Check of exactly these points. Saving other points than the
 * saved ones empties the deployment's distances. Estimating and removing
 * are not done here: they belong to the Deployments page and its sheet.
 * The rules and the texts of the steps are in `lib/distance-reference.ts`.
 */

import { t } from "i18next";
import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, ArrowRight, ChevronLeft, ChevronRight, Image as ImageIcon, Loader2, Scissors, Trash2 } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Circle, Group, Image as KonvaImage, Label, Tag, Text } from "react-konva";
import { toast } from "sonner";

import { distanceApi, modelSetupRequired, type DistanceCheckProgress } from "../../api/distance";
import { fileQueryOptions } from "../../api/files";
import type {
  DistanceCheckResponse,
  DistanceFit,
  DistancePicture,
  DistanceReferenceInput,
  SetupModel,
} from "../../api/types";
import { formatCameraDateTime } from "../../lib/datetime";
import { OVERLAY_FONT_FAMILY, PILL_BG } from "../../lib/detection-overlay";
import {
  MAX_M,
  MIN_M,
  MIN_POINTS,
  OVERVIEW_PICTURES,
  POINT_ADVICE,
  REFERENCE_STEPS,
  browsable,
  checkProgressText,
  isCandidate,
  formatMetres,
  onPicture,
  parseMetres,
  sameReference,
  spreadOverTime,
  isLargeError,
  type ReferenceStep,
} from "../../lib/distance-reference";
import { invalidateAfterReferenceChange } from "../../lib/invalidate-label-queries";
import { steppedFrame } from "../../lib/track-utils";
import { ModelSetupDialog } from "../models/ModelSetupDialog";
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
import { Button } from "../ui/button";
import { Callout } from "../ui/callout";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "../ui/dialog";
import { Input } from "../ui/input";
import { Kbd } from "../ui/kbd";
import { Slider } from "../ui/slider";
import { StartTruncatedPath } from "../ui/start-truncated-path";
import { StepBar } from "../ui/step-bar";
import { Switch } from "../ui/switch";
import { TooltipProvider } from "../ui/tooltip";
import { WhyOff } from "../ui/why-off";
import { AnnotationCanvas } from "../verify/AnnotationCanvas";
import { FrameThumbnail } from "../verify/FrameThumbnail";
import { PictureCard } from "../verify/PictureCard";
import { DetailCard } from "../verify/VerifyDetailShell";

/** How the dialog closed: `next` after "Save and next deployment". */
type OnClose = (result: { next: boolean }) => void;

interface DistanceReferenceDialogProps {
  deploymentId: string | null;
  /** The deployment as the table shows it. */
  deployment: { name: string; folderPath: string | null; siteName: string };
  /** Whether the table has a deployment after this one to go on with. */
  hasNext: boolean;
  /** Opens the split dialog; omitted when the deployment cannot be split. */
  onSplit?: () => void;
  onClose: OnClose;
}

/** A point as the user edits it: the metres as typed. */
interface DraftPoint extends DistancePicture {
  x: number;
  y: number;
  text: string;
}

/** The last Check: what was checked and what came back. A saved reference
 *  opens as a Check without pictures. */
interface Checked {
  input: DistanceReferenceInput;
  fit: DistanceFit;
  result: DistanceCheckResponse | null;
}

/** The one message a step shows under its cards. */
interface Message {
  variant: "error" | "warning";
  text: string;
  /** A failed Check: the message offers to try again. */
  onRetry?: () => void;
}

const STEP_IDS = REFERENCE_STEPS.map((s) => s.id);
/** How strongly the depth colours lie over the reference image. */
const DEPTH_OPACITY = 0.5;
/** A point's marker: a numbered circle, the same on the picture and in
 *  the rows of the panel. */
const MARKER_PX = 22;
const noop = () => {};
/** What the main button of each step says: its own action, not "Next". */
const MAIN_ACTION: Record<ReferenceStep, string> = {
  camera: t("distance.action.oneCamera", "One camera, one position"),
  reference: t("distance.action.usePicture", "Use this picture"),
  points: t("distance.action.checkPoints", "Check the points"),
  check: t("distance.action.save", "Save"),
};

/** The draft as one string, to tell whether closing would lose work. */
const snapshot = (reference: DistancePicture | null, points: DraftPoint[]) =>
  JSON.stringify([reference, points]);

export function DistanceReferenceDialog({ deploymentId, ...rest }: DistanceReferenceDialogProps) {
  if (deploymentId === null) return null;
  // Keyed, so every opening starts from what is saved.
  return <ReferenceEditor key={deploymentId} deploymentId={deploymentId} {...rest} />;
}

function ReferenceEditor({
  deploymentId,
  deployment,
  hasNext,
  onSplit,
  onClose,
}: DistanceReferenceDialogProps & { deploymentId: string }) {
  const queryClient = useQueryClient();
  const stateQuery = useQuery({
    queryKey: ["distance-reference", deploymentId],
    queryFn: () => distanceApi.getReference(deploymentId),
  });
  const filesQuery = useQuery({
    queryKey: ["distance-reference", deploymentId, "files"],
    queryFn: () => distanceApi.listFiles(deploymentId),
  });
  const files = useMemo(() => filesQuery.data ?? [], [filesQuery.data]);
  const anyEmpty = files.some((f) => f.empty);
  const anyCandidate = files.some(isCandidate);

  // The draft, filled once from what is saved or proposed.
  const [step, setStep] = useState<ReferenceStep>("camera");
  const [reference, setReference] = useState<DistancePicture | null>(null);
  const [points, setPoints] = useState<DraftPoint[]>([]);
  const [checked, setChecked] = useState<Checked | null>(null);
  // The picture in the viewer: a file and, for a video, a frame.
  const [shownPicture, setShownPicture] = useState<DistancePicture | null>(null);
  // The draft as it opened, or null until it has.
  const [opened, setOpened] = useState<string | null>(null);
  useEffect(() => {
    const state = stateQuery.data;
    if (!state || opened !== null) return;
    const saved = state.reference;
    const start = saved?.reference ?? state.proposed;
    const draft = (saved?.points ?? []).map(({ distance_m, ...p }) => ({
      ...p,
      text: String(distance_m),
    }));
    setReference(start);
    setShownPicture(start);
    setPoints(draft);
    if (saved) {
      setChecked({ input: saved, fit: saved.fit, result: null });
      setStep("check");
    }
    setOpened(snapshot(start, draft));
  }, [stateQuery.data, opened]);

  // Step 2 browses the pictures that look like a reference image unless
  // the user asks for all.
  const [onlyCandidates, setOnlyCandidates] = useState(true);
  const list = useMemo(
    () =>
      browsable(files, step === "reference" && onlyCandidates && anyCandidate, reference?.file_id),
    [files, step, onlyCandidates, anyCandidate, reference],
  );
  const index = list.findIndex((f) => f.id === shownPicture?.file_id);
  const item = index === -1 ? undefined : list[index];
  // A picture the list does not hold (the switch went on): back to the
  // reference image, which it always holds.
  useEffect(() => {
    if (opened !== null && shownPicture && index === -1 && reference) setShownPicture(reference);
  }, [opened, shownPicture, index, reference]);

  const onPictureStep = step !== "camera";
  const fileQuery = useQuery({
    ...fileQueryOptions(item?.id ?? ""),
    enabled: !!item && onPictureStep,
    placeholderData: keepPreviousData,
  });
  const file = fileQuery.data?.id === item?.id ? fileQuery.data : undefined;
  // The viewer keeps the last picture until the next one is in, so it is
  // not swapped for a spinner and keeps its zoom. Everything else waits
  // for `file`: a click while it loads places no point.
  const canvasFile = fileQuery.data;
  // A video opens at its cover frame.
  const shownFrame =
    file?.file_type === "video" ? (shownPicture?.frame ?? file.best_frame_number ?? 0) : null;
  const shown: DistancePicture | null = useMemo(
    () => (file ? { file_id: file.id, frame: shownFrame } : null),
    [file, shownFrame],
  );

  // Browsing is for steps 2 and 3. Step 4 shows the reference image only:
  // the Check draws its layers on it, and the other pictures have nothing
  // to show there. A point's row on step 4 goes back to step 3.
  const canBrowse = step === "reference" || step === "points";
  const go = useCallback(
    (to: number) => {
      const target = list[Math.max(0, Math.min(list.length - 1, to))];
      if (canBrowse && target) setShownPicture({ file_id: target.id, frame: null });
    },
    [list, canBrowse],
  );
  const stepFrame = useCallback(
    (dir: 1 | -1) => {
      if (!canBrowse || !file || file.file_type !== "video" || shownFrame === null) return;
      setShownPicture({ file_id: file.id, frame: steppedFrame(file, shownFrame, dir) });
    },
    [canBrowse, file, shownFrame],
  );

  // Step 2 has no "use this picture": the picture on screen when the step
  // is left, by any way out, becomes the reference image. Steps 2 and 4
  // then start on it. Step 3 starts where the points are, or else at the
  // start of the deployment: photos of a person with a sign at measured
  // distances are taken when the camera is set up, and a point needs no
  // particular picture, because each is lined up with the reference image.
  // The viewer's zoom, which it keeps from picture to picture.
  const zoom = useRef<{ resetZoom: () => void; zoomIn: () => void; zoomOut: () => void; getZoom: () => number } | null>(null);
  const goToStep = useCallback(
    (to: ReferenceStep) => {
      const next = step === "reference" && shown ? shown : reference;
      if (next !== reference) setReference(next);
      setStep(to);
      const first = points[0] ?? (files[0] && { file_id: files[0].id, frame: null });
      const start = to === "points" && first
        ? { file_id: first.file_id, frame: first.frame ?? null }
        : next;
      if (start) setShownPicture(start);
      // Step 4 is judged on the whole picture, and people come to it
      // zoomed in from clicking points.
      if (to === "check") zoom.current?.resetZoom();
    },
    [step, shown, reference, points, files],
  );
  const stepIndex = STEP_IDS.indexOf(step);
  const stepInfo = REFERENCE_STEPS[stepIndex];

  // What would be checked or saved now, or null while a distance is not
  // a number the method can use.
  const parsed = points.map((p) => parseMetres(p.text));
  const input: DistanceReferenceInput | null = useMemo(
    () =>
      reference && parsed.every((m) => m !== null)
        ? {
            reference,
            points: points.map(({ text: _text, ...p }, i) => ({ ...p, distance_m: parsed[i]! })),
          }
        : null,
    // `parsed` follows from `points`.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [reference, points],
  );
  // Why the points cannot be checked yet, or null. Step 3's main button
  // says it, and neither that button, Enter nor the step bar goes past it,
  // so step 4 always has points to check.
  const notCheckable =
    points.length < MIN_POINTS
      ? t("distance.points.addMore", "Add at least {{min}} points first", { min: MIN_POINTS })
      : !input
        ? t("distance.points.giveDistance", "Give every point a distance between {{min}} and {{max}} m", {
            min: MIN_M,
            max: MAX_M,
          })
        : null;
  const current = checked && input && sameReference(checked.input, input) ? checked : null;
  const fit = current?.fit ?? null;

  const [checkError, setCheckError] = useState<string | null>(null);
  const [progress, setProgress] = useState<DistanceCheckProgress | null>(null);
  const [setup, setSetup] = useState<SetupModel | null>(null);
  // What the last Check was started on, so a Check that failed or was
  // refused is not started again by itself: its error offers "Try again".
  const [attempted, setAttempted] = useState<DistanceReferenceInput | null>(null);
  // One Check at a time, and none that nobody looks at: a Check loads the
  // depth model, and step 4 starts one by itself. It is stopped by a new
  // Check, by leaving step 4 and by closing the dialog.
  const checkAbort = useRef<AbortController | null>(null);
  const check = useMutation({
    mutationFn: (body: DistanceReferenceInput) => {
      checkAbort.current?.abort();
      checkAbort.current = new AbortController();
      return distanceApi.check(deploymentId, body, setProgress, checkAbort.current.signal);
    },
    onMutate: (body) => {
      setCheckError(null);
      setProgress(null);
      setAttempted(body);
    },
    onSuccess: (result, body) => setChecked({ input: body, fit: result.fit, result }),
    onError: (err, body) => {
      // A stopped Check is not a failed one: step 4 may start it again.
      if (err instanceof DOMException && err.name === "AbortError") {
        setAttempted((was) => (was === body ? null : was));
        return;
      }
      const model = modelSetupRequired(err);
      if (model) setSetup(model);
      else setCheckError(err instanceof Error ? err.message : String(err));
    },
  });
  const runCheck = check.mutate;
  useEffect(() => {
    if (step !== "check") checkAbort.current?.abort();
  }, [step]);
  useEffect(() => () => checkAbort.current?.abort(), []);

  // Step 4 checks by itself whenever it has no result for the points on
  // screen: new points, and saved ones too, whose fit is stored but whose
  // layers are not. There is no Check button.
  useEffect(() => {
    if (step !== "check" || !input || current?.result || check.isPending) return;
    if (attempted && sameReference(attempted, input)) return;
    runCheck(input);
  }, [step, input, current, check.isPending, attempted, runCheck]);

  // The variable says whether to go on to the next deployment.
  const save = useMutation<void, Error, boolean>({
    mutationFn: () => distanceApi.save(deploymentId, { ...input!, fit: fit! }),
    onSuccess: (_, next) => {
      invalidateAfterReferenceChange(queryClient, deploymentId);
      toast.success(t("distance.save.done", "Reference points saved"), {
        description: next
          ? undefined
          : t("distance.save.next", "To estimate the distances, select the deployment in the table."),
      });
      onClose({ next });
    },
    onError: (err) => toast.error(t("distance.save.failed", "Could not save the reference points"), {
      description: err instanceof Error ? err.message : String(err),
    }),
  });
  // Not while a Check runs: the step shows only the wait then.
  const canSave = !!fit && !save.isPending && !check.isPending;

  // Closing asks first when it would lose work, and only then.
  const [confirmClose, setConfirmClose] = useState(false);
  const requestClose = () => {
    if (opened !== null && snapshot(reference, points) !== opened) setConfirmClose(true);
    else onClose({ next: false });
  };

  const [newPoint, setNewPoint] = useState<number | null>(null);
  // Where the slider's thumb is while it is dragged. The picture only
  // follows on release: every picture on the way would be a full-size
  // download, and for a video a frame the backend decodes.
  const [dragged, setDragged] = useState<number | null>(null);
  const addPoint = (x: number, y: number) => {
    if (!shown || step !== "points") return;
    setNewPoint(points.length);
    setPoints((prev) => [...prev, { ...shown, x, y, text: "" }]);
  };

  // The one main action of the step: the button on the right, and Enter.
  const mainAction = () => {
    if (step === "check") {
      if (canSave) save.mutate(false);
    } else if (!(step === "points" && notCheckable)) {
      goToStep(STEP_IDS[stepIndex + 1]);
    }
  };
  // The control the mouse last pressed. A click leaves the focus on it, and
  // Enter would then press it again: flip the switch back, go Back once
  // more, step another picture. Enter is the step's main action here, as
  // the main button shows, so only a control reached with Tab keeps Enter
  // for itself. Space still presses the focused control either way.
  const clicked = useRef<Element | null>(null);
  useEffect(() => {
    const onPointer = (e: PointerEvent) => {
      clicked.current = (e.target as Element).closest("button");
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Tab") clicked.current = null;
      // A window on top of this one has the keys, and so has a field.
      if (setup || confirmClose) return;
      const target = e.target as HTMLElement;
      const arrow = e.key === "ArrowLeft" || e.key === "ArrowRight";
      // A point's metres field gives Left and Right to the browsing, so
      // they keep working right after a click adds a point: the field
      // closes first, or typing would go to a point on another picture.
      // Every other key stays the field's.
      if (target instanceof HTMLInputElement && target.dataset.metres !== undefined && arrow) {
        target.blur();
      } else if (target instanceof HTMLInputElement || target instanceof HTMLTextAreaElement) {
        return;
      }
      if (e.key === "Enter") {
        // Enter on a button reached with Tab is that button's own click.
        if (target instanceof HTMLButtonElement && target !== clicked.current) return;
        e.preventDefault();
        mainAction();
      } else if (onPictureStep && arrow) {
        // The slider moves by the arrows itself while it has the focus.
        if (target.getAttribute("role") === "slider") return;
        e.preventDefault();
        const dir = e.key === "ArrowRight" ? 1 : -1;
        if (e.shiftKey) stepFrame(dir);
        else go(index + dir);
      }
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("pointerdown", onPointer, true);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("pointerdown", onPointer, true);
    };
  });

  // The depth map over the reference image, for the eye only: the model's
  // own depth as colours and the distance lines from the points, on and
  // off together with one switch.
  const [showDepthMap, setShowDepthMap] = useState(true);
  const onReference = !!(shown && reference && onPicture(reference, shown));
  // Both belong to the last step.
  const pictures = step === "check" && onReference ? (current?.result ?? null) : null;
  const depthImage = useLoadedImage(pictures?.depth_picture ?? null);
  const linesImage = useLoadedImage(pictures?.lines_picture ?? null);
  const saved = stateQuery.data?.reference ?? null;
  const referenceFile = files.find((f) => f.id === reference?.file_id);
  const overview = useMemo(() => spreadOverTime(files, OVERVIEW_PICTURES), [files]);
  const dated = files.filter((f) => f.captured_at_local !== null);
  // From the first picture's day to the last one's, both counted.
  const days =
    dated.length > 0
      ? Math.round(
          (Date.parse(dated[dated.length - 1].captured_at_local!.slice(0, 10)) -
            Date.parse(dated[0].captured_at_local!.slice(0, 10))) /
            86_400_000,
        ) + 1
      : null;
  const period =
    days === null
      ? t("distance.picture.noTime", "No capture time")
      : t("distance.deployment.days", {
          count: days,
          defaultValue_one: "{{count}} day",
          defaultValue_other: "{{count}} days",
        });

  // The step's one message: the first of these that holds.
  // On step 2 the picture on screen is the one that becomes the reference.
  const candidate = step === "reference" ? item : referenceFile;
  const notEmpty =
    candidate && !candidate.empty
      ? anyEmpty
        ? t("distance.reference.notEmpty", "The reference image shows an animal, a person or a vehicle. Pick an empty picture if you can.")
        : t("distance.reference.noneEmpty", "This deployment has no empty picture. Pick the one with the least in front of the scene.")
      : null;
  const message = ((): Message | null => {
    const warning = (text: string | null | undefined): Message | null =>
      text ? { variant: "warning", text } : null;
    if (step === "reference") return warning(notEmpty);
    if (step === "points") {
      if (points.some((p, i) => p.text !== "" && parsed[i] === null)) {
        return {
          variant: "error",
          text: t("distance.points.outOfRange", "A distance has to be between {{min}} and {{max}} m.", {
            min: MIN_M,
            max: MAX_M,
          }),
        };
      }
      // What is still missing is on the main button, which is off until
      // then, and the advice on good points is in the Tips card.
      return null;
    }
    if (step === "check") {
      if (checkError) {
        return { variant: "error", text: checkError, onRetry: () => input && runCheck(input) };
      }
      if (!fit || !input) return null;
      if (saved && !sameReference(saved, input)) {
        return warning(t("distance.save.removesOld", "Saving these points removes the distances estimated with the old ones."));
      }
      // How good the fit is shows in the error table, not as a warning.
      return warning(notEmpty);
    }
    return null;
  })();

  const overlay = ({ width, height, zoom }: { width: number; height: number; zoom: number }) => (
    <>
      {showDepthMap && depthImage && (
        <KonvaImage image={depthImage} width={width} height={height} opacity={DEPTH_OPACITY} />
      )}
      {showDepthMap && linesImage && (
        <>
          <KonvaImage image={linesImage} width={width} height={height} />
          {pictures?.line_labels.map((label) => (
            <Label key={label.distance_m} x={label.x * width} y={label.y * height}
              scaleX={1 / zoom} scaleY={1 / zoom} offsetY={9} listening={false}>
              <Tag fill={PILL_BG} cornerRadius={3} />
              <Text text={`${label.distance_m} m`} fontFamily={OVERLAY_FONT_FAMILY} fontSize={11}
                fontStyle="bold" fill="white" padding={3} />
            </Label>
          ))}
        </>
      )}
      {/* The points only where they are set. Step 4 shows the result on
          the reference image; a point's row there goes back to step 3. */}
      {shown &&
        step === "points" &&
        points.map((p, i) =>
          onPicture(p, shown) ? (
            <Group key={i} x={p.x * width} y={p.y * height} scaleX={1 / zoom} scaleY={1 / zoom}>
              <Circle radius={MARKER_PX / 2} fill={PILL_BG} stroke="white" strokeWidth={2} />
              <Text
                text={String(i + 1)}
                fontFamily={OVERLAY_FONT_FAMILY}
                fontSize={12}
                fontStyle="bold"
                fill="white"
                width={MARKER_PX}
                height={MARKER_PX}
                offsetX={MARKER_PX / 2}
                offsetY={MARKER_PX / 2}
                align="center"
                verticalAlign="middle"
              />
            </Group>
          ) : null,
        )}
    </>
  );

  // The media of step 1: pictures spread over the deployment.
  const collage = (
    <div className="grid min-h-0 flex-1 grid-cols-4 gap-2" style={{ gridAutoRows: "1fr" }}>
      {overview.map((f) => (
        <div key={f.id} className="relative min-h-0 overflow-hidden rounded-md bg-black/95">
          <FrameThumbnail fileId={f.id} file={undefined} detectionThreshold={1} fit="cover"
            className="h-full w-full" />
          <span className="absolute bottom-1 left-1 rounded bg-black/60 px-1.5 py-0.5 text-xs text-white">
            {formatCameraDateTime(f.captured_at_local) || t("distance.picture.noTime", "No capture time")}
          </span>
        </div>
      ))}
    </div>
  );

  // The media of the other steps: one picture, and under it where it is
  // in the deployment with the ways to move.
  const viewer = (
    <div className="flex min-h-0 flex-1 flex-col gap-2">
      <div className="flex min-h-0 flex-1 select-none items-center justify-center overflow-hidden rounded-lg bg-black/95 p-2">
        {canvasFile ? (
          <AnnotationCanvas
            file={canvasFile}
            frameNumber={
              file && shownFrame !== null && shownFrame !== file.best_frame_number
                ? shownFrame
                : undefined
            }
            detectionThreshold={1}
            selectedDetectionId={null}
            onSelectDetection={noop}
            drawMode={false}
            onDrawModeChange={noop}
            onScrubFrame={(delta) => stepFrame(delta > 0 ? 1 : -1)}
            showAllBoxes={false}
            readOnly
            boxesHidden
            onImageClick={addPoint}
            overlay={overlay}
            keepZoom
            zoomFnRef={zoom}
          />
        ) : (
          <Loader2 className="h-5 w-5 animate-spin text-white/60" />
        )}
      </div>
      <div className="flex shrink-0 items-center gap-3 text-sm">
        <div className="flex gap-1">
          <Button variant="ghost" size="icon" className="h-7 w-7" title={t("distance.viewer.previous", "Previous (←)")}
            onClick={() => go(index - 1)} disabled={!canBrowse || index <= 0}>
            <ChevronLeft className="h-4 w-4" />
          </Button>
          <Button variant="ghost" size="icon" className="h-7 w-7" title={t("distance.viewer.next", "Next (→)")}
            onClick={() => go(index + 1)} disabled={!canBrowse || index >= list.length - 1}>
            <ChevronRight className="h-4 w-4" />
          </Button>
        </div>
        <Slider
          className="flex-1"
          aria-label={t("distance.viewer.picture", "Picture")}
          min={0}
          max={Math.max(1, list.length - 1)}
          disabled={!canBrowse || list.length < 2}
          value={[dragged ?? Math.max(0, index)]}
          onValueChange={([to]) => setDragged(to)}
          onValueCommit={([to]) => {
            setDragged(null);
            go(to);
          }}
        />
        {/* The position only: the picture card says when it was taken. */}
        <span className="shrink-0 text-xs tabular-nums text-muted-foreground">
          {shownFrame === null
            ? t("distance.viewer.position", "{{number}} of {{total}}", {
                number: (dragged ?? index) + 1,
                total: list.length,
              })
            : t("distance.viewer.positionFrame", "{{number}} of {{total}}, frame {{frame}}", {
                number: (dragged ?? index) + 1,
                total: list.length,
                frame: shownFrame,
              })}
        </span>
        {file?.file_type === "video" && (
          <div className="flex gap-1">
            <Button variant="outline" size="sm" className="min-h-7 py-0.5" title={t("distance.viewer.frameBackKey", "Shift + ←")}
              disabled={!canBrowse} onClick={() => stepFrame(-1)}>
              {t("distance.viewer.frameBack", "Frame back")}
            </Button>
            <Button variant="outline" size="sm" className="min-h-7 py-0.5" title={t("distance.viewer.frameOnKey", "Shift + →")}
              disabled={!canBrowse} onClick={() => stepFrame(1)}>
              {t("distance.viewer.frameOn", "Frame on")}
            </Button>
          </div>
        )}
      </div>
    </div>
  );

  // One row per point: its marker, its metres, on step 4 its error, and its
  // buttons on the right. Fixed widths, so the rows read as columns.
  const pointRows = (editable: boolean) =>
    points.map((p, i) => {
      const pointFit = editable ? undefined : fit?.points[i];
      const invalid = p.text !== "" && parsed[i] === null;
      return (
        <div key={i} className="flex items-center gap-2">
          <PointMarker n={i + 1} />
          {editable ? (
            <Input
              className="h-8 w-16"
              inputMode="decimal"
              data-metres
              value={p.text}
              autoFocus={i === newPoint}
              aria-invalid={invalid}
              onFocus={() => setNewPoint(null)}
              // Enter is done with the field, as everywhere.
              onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
              onChange={(e) =>
                setPoints((prev) =>
                  prev.map((q, j) => (j === i ? { ...q, text: e.target.value } : q)),
                )
              }
            />
          ) : (
            // The unit inside the value, so the heading above is over all of it.
            <span className="w-16 text-right tabular-nums">{p.text} m</span>
          )}
          {editable && <span className="text-muted-foreground">m</span>}
          {pointFit && (
            <span className={`w-16 text-right tabular-nums ${isLargeError(parseMetres(p.text) ?? 0, pointFit.left_out_error_m) ? "text-bad-ink font-semibold" : ""}`}>
              {signed(pointFit.left_out_error_m)}
            </span>
          )}
          <span className="flex-1" />
          {/* The row's actions, on the right. The first is always there, also
              for a point on the picture on screen: a button some rows have
              and others lack reads as noise. */}
          <div className="flex items-center">
            <Button variant="ghost" size="icon" className="h-7 w-7" title={t("distance.points.goTo", "Go to its picture")}
              onClick={() => {
                setStep("points");
                setShownPicture(p);
              }}>
              <ImageIcon className="h-4 w-4" />
            </Button>
            {editable && (
              <Button variant="ghost" size="icon" className="h-7 w-7" title={t("distance.points.remove", "Remove this point")}
                onClick={() => setPoints((prev) => prev.filter((_, j) => j !== i))}>
                <Trash2 className="h-4 w-4" />
              </Button>
            )}
          </div>
        </div>
      );
    });

  // The first card of every picture step, as in the Labels viewers: the
  // picture on screen.
  const pictureCard = (extra?: ReactNode) =>
    file && (
      <PictureCard filePath={file.file_path} fileType={file.file_type}
        capturedAt={item?.captured_at_local}>
        {extra}
      </PictureCard>
    );

  // The cards of each step: what the state is, then what can be done.
  // A control that does not apply is disabled, not hidden, so the column
  // does not jump.
  const cards: Record<ReferenceStep, ReactNode> = {
    camera: (
      <DetailCard title={t("distance.deployment.title", "Deployment")}>
        <dl className="space-y-1.5">
          <Fact label={t("deployments.column.folder", "Folder")}>
            {deployment.folderPath ? <StartTruncatedPath path={deployment.folderPath} /> : t("distance.deployment.noFolder", "None")}
          </Fact>
          <Fact label={t("deployments.column.site", "Site")}>{deployment.siteName}</Fact>
          <Fact label={t("distance.deployment.pictures", "Pictures")}>{files.length}</Fact>
          <Fact label={t("distance.deployment.first", "First")}>
            {formatCameraDateTime(dated[0]?.captured_at_local ?? null) || t("distance.picture.noTime", "No capture time")}
          </Fact>
          <Fact label={t("distance.deployment.last", "Last")}>
            {formatCameraDateTime(dated[dated.length - 1]?.captured_at_local ?? null) ||
              t("distance.picture.noTime", "No capture time")}
          </Fact>
          <Fact label={t("deployments.column.period", "Period")}>{period}</Fact>
        </dl>
      </DetailCard>
    ),

    reference: (
      <>
        {pictureCard(item && <div>{item.empty ? t("distance.picture.empty", "Empty") : t("distance.picture.notEmpty", "Not empty")}</div>)}
        <DetailCard title={t("distance.reference.browse", "Browse")}>
          <label className="flex items-center gap-2 text-xs">
            <Switch checked={onlyCandidates && anyCandidate} disabled={!anyCandidate}
              onCheckedChange={setOnlyCandidates} />
            {t("distance.reference.onlyEmpty", "Show only empties around midday")}
          </label>
        </DetailCard>
      </>
    ),

    points: (
      <>
        {pictureCard()}
        <DetailCard title={t("distance.points.tips", "Tips")}>
          <ul className="list-disc space-y-1 pl-4 text-xs text-muted-foreground">
            {POINT_ADVICE.map((line, i) => (
              <li key={i}>{line}</li>
            ))}
          </ul>
        </DetailCard>
        <DetailCard title={t("distance.step.points", "Points")}>
          {points.length === 0 ? (
            <p className="text-sm text-muted-foreground">{t("distance.points.none", "No points yet.")}</p>
          ) : (
            <div className="space-y-2 text-sm">{pointRows(true)}</div>
          )}
        </DetailCard>
      </>
    ),

    check: (
      <>
        {pictureCard()}
        <DetailCard title={t("distance.fit.title", "Fit")}>
          <dl className="space-y-1.5">
            <Fact label={t("distance.fit.average", "Average error")}
              title={t("distance.fit.averageHelp", "The average size of the errors below, without their sign")}>
              {fit ? formatMetres(fit.expected_error_m) : t("distance.fit.notChecked", "Not checked")}
            </Fact>
          </dl>
          {fit && (
            // A hairline between the summary and the table of points.
            <div className="mt-3 space-y-2 border-t pt-3 text-sm">
              {/* Headings over the columns of the rows below: the same
                  fixed widths, right-aligned like the numbers. */}
              <div className="flex items-center gap-2 text-xs text-muted-foreground">
                <span style={{ width: MARKER_PX }} />
                <span className="w-16 text-right">{t("distance.fit.distance", "Distance")}</span>
                <span className="w-16 text-right"
                  title={t("distance.fit.errorHelp", "How far the fit misses this point when it is left out")}>
                  {t("distance.fit.error", "Error")}
                </span>
              </div>
              {pointRows(false)}
            </div>
          )}
        </DetailCard>
        <DetailCard title={t("distance.depthMap.title", "Depth map")}>
          <label className="flex items-center gap-2 text-xs">
            <Switch checked={showDepthMap} disabled={!pictures} onCheckedChange={setShowDepthMap} />
            {t("distance.depthMap.show", "Show the depth map")}
          </label>
        </DetailCard>
      </>
    ),
  };

  const loading = stateQuery.isLoading || filesQuery.isLoading;
  const checking = step === "check" && check.isPending;

  return (
    <>
      <Dialog open onOpenChange={(open) => !open && requestClose()}>
        <DialogContent
          // The box itself takes the focus, not its first button, so the
          // keys work at once and no control shows a ring. Left to itself
          // the focus stays on whatever opened the dialog: the row menu's
          // button, where Enter opened that menu again behind the dialog.
          // It needs no ring around the whole dialog for that.
          className="flex flex-col gap-4 outline-none"
          style={{ width: "95vw", height: "92vh", maxWidth: "95vw", maxHeight: "95vh" }}
          onOpenAutoFocus={(e) => {
            e.preventDefault();
            (e.currentTarget as HTMLElement).focus();
          }}
        >
          {/* 1 and 2. What this is and for which deployment, and the steps. */}
          {/* The fixed frame, set off from the step under it by one line
              across the dialog, as the folder run sets off its step bar. */}
          <div className="-mx-6 grid shrink-0 grid-cols-[1fr_auto_1fr] items-center gap-4 border-b px-6 pb-4 pr-14">

            <DialogTitle className="truncate">
              {t("distance.info.points", "Reference points")}
              <span className="ml-2 text-sm font-normal text-muted-foreground">{deployment.name}</span>
            </DialogTitle>
            <div className="w-[36rem] max-w-full">
              <StepBar
                steps={[...REFERENCE_STEPS]}
                current={step}
                reachable={notCheckable ? STEP_IDS.indexOf("points") : STEP_IDS.length - 1}
                onStepClick={goToStep}
              />
            </div>
          </div>

          {/* 3. What this step is for. */}
          <div className="shrink-0 space-y-1">
            <h3 className="text-base font-semibold">{stepInfo.heading}</h3>
            <DialogDescription>{stepInfo.text}</DialogDescription>
          </div>

          {loading ? (
            <div className="flex flex-1 items-center justify-center">
              <Loader2 className="h-5 w-5 animate-spin text-muted-foreground" />
            </div>
          ) : files.length === 0 ? (
            <p className="flex-1 text-sm text-muted-foreground">
              {t("distance.deployment.noFiles", "This deployment has no photos or videos.")}
            </p>
          ) : (
            <div className="relative flex min-h-0 flex-1 gap-1">
              {/* Nothing of step 4 means anything before the Check is done,
                  so the step is only the wait until then. It covers the
                  step rather than replacing it: the picture stays loaded
                  underneath and shows with its layers at once. */}
              {checking && (
                <div
                  // -right-3: the panel reaches 3 past the body (its -mr-3).
                  className="absolute inset-y-0 -right-3 left-0 z-10 flex items-center justify-center bg-background">
                  <div className="flex w-80 flex-col items-center gap-3 rounded-lg border bg-muted/40 p-6 text-center">
                    <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
                    <p className="text-sm font-medium">{checkProgressText(progress)}</p>
                    <p className="text-xs text-muted-foreground">
                      {t("distance.check.help", "The model runs on the reference image and on every picture with a point.")}
                    </p>
                  </div>
                </div>
              )}
              {/* 4. The media. */}
              <div className="flex min-h-0 min-w-0 flex-1 flex-col">
                {step === "camera" ? collage : viewer}
              </div>
              {/* 5 and 6. The step's cards, and its one message under them. */}
              <div className="-mr-3 flex w-80 shrink-0 flex-col">
                {/* No padding at the bottom: the scroll shade sticks to the
                    end of the content box, so padding lifted it above the
                    panel's edge. The message below brings its own space. */}
                <div className="scroll-shade min-h-0 flex-1 overflow-y-auto [&>div:first-child]:mt-0">
                  {cards[step]}
                </div>
                {message && (
                  <div className="shrink-0 px-3 pt-3">
                    <Callout variant={message.variant} size="compact"
                      action={message.onRetry && (
                        <Button variant="outline" size="sm" className="min-h-7 py-0.5"
                          onClick={message.onRetry}>
                          {t("common.tryAgain", "Try again")}
                        </Button>
                      )}>
                      {message.text}
                    </Callout>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* 7. Back on the left, the one main action on the right, under the
              same hairline as the header, from edge to edge. */}
          <TooltipProvider delayDuration={100}>
          <div className="-mx-6 flex shrink-0 flex-wrap items-center gap-2 border-t px-6 pt-4">
            <Button variant="outline" disabled={stepIndex === 0}
              onClick={() => goToStep(STEP_IDS[stepIndex - 1])}>
              <ArrowLeft className="mr-2 h-4 w-4" />
              {t("distance.action.back", "Back")}
            </Button>
            <span className="flex-1" />
            {step === "check" ? (
              <>
                <WhyOff reason={hasNext ? null : t("distance.save.last", "This is the last deployment in the table")}>
                  <Button variant="outline" disabled={!canSave || !hasNext}
                    onClick={() => save.mutate(true)}>
                    {t("distance.save.andNext", "Save and next deployment")}
                  </Button>
                </WhyOff>
                <Button disabled={!canSave} onClick={mainAction}>
                  {save.isPending ? t("distance.save.busy", "Saving...") : MAIN_ACTION.check}
                  <Kbd onPrimary>⏎</Kbd>
                </Button>
              </>
            ) : (
              <>
                {/* Step 1 is a question, so its buttons are the two answers:
                    split, or go on. */}
                {step === "camera" && (
                  <WhyOff reason={onSplit ? null : t("distance.camera.noSubfolders", "This deployment has no subfolders to split by")}>
                    <Button variant="outline" disabled={!onSplit} onClick={onSplit}>
                      <Scissors className="mr-2 h-4 w-4" />
                      {t("distance.camera.split", "Split this deployment")}
                    </Button>
                  </WhyOff>
                )}
                <WhyOff reason={step === "points" ? notCheckable : null}>
                  <Button disabled={step === "points" && !!notCheckable} onClick={mainAction}>
                    {MAIN_ACTION[step]}
                    <ArrowRight className="ml-2 h-4 w-4" />
                    <Kbd onPrimary>⏎</Kbd>
                  </Button>
                </WhyOff>
              </>
            )}
          </div>
          </TooltipProvider>
        </DialogContent>
      </Dialog>

      <AlertDialog open={confirmClose} onOpenChange={setConfirmClose}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t("distance.close.title", "Close without saving?")}</AlertDialogTitle>
            <AlertDialogDescription>
              {t("distance.close.help", "The changes to the reference points of {{name}} are not saved.", {
                name: deployment.name,
              })}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t("distance.close.keep", "Keep editing")}</AlertDialogCancel>
            <AlertDialogAction onClick={() => onClose({ next: false })}>
              {t("distance.close.confirm", "Close without saving")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>

      <ModelSetupDialog
        models={setup ? [setup] : null}
        onClose={(ready) => {
          setSetup(null);
          if (ready && input) runCheck(input);
          else setCheckError(t("distance.check.needsModel", "The points can only be checked with the depth model."));
        }}
      />
    </>
  );
}

/** One fact in a card: what it is on the left, its value on the right. */
function Fact({ label, title, children }: { label: string; title?: string; children: ReactNode }) {
  return (
    <div className="flex justify-between gap-3 text-sm">
      <dt className="shrink-0 text-muted-foreground" title={title}>{label}</dt>
      <dd className="min-w-0 truncate text-right">{children}</dd>
    </div>
  );
}

/** A point's number in a circle, as the picture draws it. */
function PointMarker({ n }: { n: number }) {
  return (
    <span
      className="flex shrink-0 items-center justify-center rounded-full border-2 border-white text-xs font-bold text-white"
      style={{ width: MARKER_PX, height: MARKER_PX, background: PILL_BG }}
    >
      {n}
    </span>
  );
}

function signed(metres: number): string {
  return `${metres >= 0 ? "+" : "-"}${formatMetres(Math.abs(metres))}`;
}

/** A data URL as a loaded image for Konva, or null until it is. */
function useLoadedImage(url: string | null): HTMLImageElement | null {
  const [loaded, setLoaded] = useState<{ url: string; image: HTMLImageElement } | null>(null);
  useEffect(() => {
    if (!url) return;
    const image = new Image();
    image.onload = () => setLoaded({ url, image });
    image.src = url;
  }, [url]);
  return url && loaded?.url === url ? loaded.image : null;
}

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

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, ArrowRight, ChevronLeft, ChevronRight, Image as ImageIcon, Loader2, Scissors, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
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
  MIN_POINTS,
  OVERVIEW_PICTURES,
  REFERENCE_STEPS,
  browsable,
  checkProgressText,
  isCandidate,
  formatMetres,
  mainWarning,
  onPicture,
  parseMetres,
  sameReference,
  spreadOverTime,
  worstPoint,
  type ReferenceStep,
} from "../../lib/distance-reference";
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
  variant: "error" | "warning" | "info";
  text: string;
  /** Work in progress: a spinner in place of the icon. */
  busy?: boolean;
}

const STEP_IDS = REFERENCE_STEPS.map((s) => s.id);
/** How strongly the depth colours lie over the reference image. */
const DEPTH_OPACITY = 0.5;
const noop = () => {};
/** What the main button of each step says: its own action, not "Next". */
const MAIN_ACTION: Record<ReferenceStep, string> = {
  camera: "One camera, one position",
  reference: "Use this picture",
  points: "Check the points",
  check: "Save",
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
  });
  const file = fileQuery.data?.id === item?.id ? fileQuery.data : undefined;
  // A video opens at its cover frame.
  const shownFrame =
    file?.file_type === "video" ? (shownPicture?.frame ?? file.best_frame_number ?? 0) : null;
  const shown: DistancePicture | null = useMemo(
    () => (file ? { file_id: file.id, frame: shownFrame } : null),
    [file, shownFrame],
  );

  const go = useCallback(
    (to: number) => {
      const target = list[Math.max(0, Math.min(list.length - 1, to))];
      if (target) setShownPicture({ file_id: target.id, frame: null });
    },
    [list],
  );
  const stepFrame = useCallback(
    (dir: 1 | -1) => {
      if (!file || file.file_type !== "video" || shownFrame === null) return;
      setShownPicture({ file_id: file.id, frame: steppedFrame(file, shownFrame, dir) });
    },
    [file, shownFrame],
  );

  // Step 2 has no "use this picture": the picture on screen when the step
  // is left, by any way out, becomes the reference image. Every picture
  // step then starts on it.
  const goToStep = useCallback(
    (to: ReferenceStep) => {
      const next = step === "reference" && shown ? shown : reference;
      if (next !== reference) setReference(next);
      setStep(to);
      if (next) setShownPicture(next);
    },
    [step, shown, reference],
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
  const checkable = input !== null && input.points.length >= MIN_POINTS;
  const current = checked && input && sameReference(checked.input, input) ? checked : null;
  const fit = current?.fit ?? null;
  const worst = worstPoint(fit);

  const [checkError, setCheckError] = useState<string | null>(null);
  const [progress, setProgress] = useState<DistanceCheckProgress | null>(null);
  const [setup, setSetup] = useState<SetupModel | null>(null);
  // What the last Check was started on, so a Check that failed or was
  // refused is not started again by itself.
  const [attempted, setAttempted] = useState<DistanceReferenceInput | null>(null);
  const check = useMutation({
    mutationFn: (body: DistanceReferenceInput) =>
      distanceApi.check(deploymentId, body, setProgress),
    onMutate: (body) => {
      setCheckError(null);
      setProgress(null);
      setAttempted(body);
    },
    onSuccess: (result, body) => setChecked({ input: body, fit: result.fit, result }),
    onError: (err) => {
      const model = modelSetupRequired(err);
      if (model) setSetup(model);
      else setCheckError(err instanceof Error ? err.message : String(err));
    },
  });
  const runCheck = check.mutate;

  // On the last step a Check starts by itself for points it has not seen.
  useEffect(() => {
    if (step !== "check" || !checkable || !input || current || check.isPending) return;
    if (attempted && sameReference(attempted, input)) return;
    runCheck(input);
  }, [step, checkable, input, current, check.isPending, attempted, runCheck]);

  // The variable says whether to go on to the next deployment.
  const save = useMutation<void, Error, boolean>({
    mutationFn: () => distanceApi.save(deploymentId, { ...input!, fit: fit! }),
    onSuccess: (_, next) => {
      // Saving other points empties distances, which the status on the
      // Deployments page counts.
      void queryClient.invalidateQueries({ queryKey: ["distance-reference", deploymentId] });
      void queryClient.invalidateQueries({ queryKey: ["deployment-stats"] });
      toast.success("Reference points saved", {
        description: next ? undefined : "Estimate the distances on the Deployments page.",
      });
      onClose({ next });
    },
    onError: (err) => toast.error("Could not save the reference points", {
      description: err instanceof Error ? err.message : String(err),
    }),
  });
  const canSave = !!fit && !save.isPending;

  // Closing asks first when it would lose work, and only then.
  const [confirmClose, setConfirmClose] = useState(false);
  const requestClose = () => {
    if (opened !== null && snapshot(reference, points) !== opened) setConfirmClose(true);
    else onClose({ next: false });
  };

  const [newPoint, setNewPoint] = useState<number | null>(null);
  const addPoint = (x: number, y: number) => {
    if (!shown || step !== "points") return;
    setNewPoint(points.length);
    setPoints((prev) => [...prev, { ...shown, x, y, text: "" }]);
  };

  // The one main action of the step: the button on the right, and Enter.
  const mainAction = () => {
    if (step !== "check") goToStep(STEP_IDS[stepIndex + 1]);
    else if (canSave) save.mutate(false);
  };
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      // A window on top of this one has the keys, and so has a field.
      if (setup || confirmClose) return;
      const target = e.target as HTMLElement;
      if (target instanceof HTMLInputElement || target instanceof HTMLTextAreaElement) return;
      if (e.key === "Enter") {
        // Enter on a focused button is that button's own click.
        if (target instanceof HTMLButtonElement) return;
        e.preventDefault();
        mainAction();
      } else if (onPictureStep && (e.key === "ArrowLeft" || e.key === "ArrowRight")) {
        // The slider moves by the arrows itself while it has the focus.
        if (target.getAttribute("role") === "slider") return;
        e.preventDefault();
        const dir = e.key === "ArrowRight" ? 1 : -1;
        if (e.shiftKey) stepFrame(dir);
        else go(index + dir);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  // Two layers over the reference image, for the eye only: the model's
  // own depth as colours, and the distance lines from the points.
  const [showDepth, setShowDepth] = useState(true);
  const [showLines, setShowLines] = useState(true);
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
  const period = days === null ? "No capture time" : `${days} ${days === 1 ? "day" : "days"}`;

  // The step's one message: the first of these that holds.
  // On step 2 the picture on screen is the one that becomes the reference.
  const candidate = step === "reference" ? item : referenceFile;
  const notEmpty =
    candidate && !candidate.empty
      ? anyEmpty
        ? "The reference image shows an animal, a person or a vehicle. Pick an empty picture if you can."
        : "This deployment has no empty picture. Pick the one with the least in front of the scene."
      : null;
  const message = ((): Message | null => {
    const warning = (text: string | null | undefined): Message | null =>
      text ? { variant: "warning", text } : null;
    if (step === "reference") return warning(notEmpty);
    if (step === "points") {
      if (points.some((p, i) => p.text !== "" && parsed[i] === null)) {
        return { variant: "error", text: "A distance has to be between 1 and 25 m." };
      }
      if (points.length < MIN_POINTS) {
        return { variant: "info", text: `Add at least ${MIN_POINTS} points.` };
      }
      if (!input) return { variant: "info", text: "Type the metres of every point." };
      return warning(mainWarning(input.points, null));
    }
    if (step === "check") {
      if (checkError) return { variant: "error", text: checkError };
      if (check.isPending) return { variant: "info", text: checkProgressText(progress), busy: true };
      if (!checkable) {
        return { variant: "info", text: `Give at least ${MIN_POINTS} points a distance first.` };
      }
      if (!fit || !input) return null;
      if (saved && !sameReference(saved, input)) {
        return warning("Saving these points removes the distances estimated with the old ones.");
      }
      return warning(mainWarning(input.points, fit) ?? notEmpty);
    }
    return null;
  })();

  const overlay = ({ width, height, zoom }: { width: number; height: number; zoom: number }) => (
    <>
      {showDepth && depthImage && (
        <KonvaImage image={depthImage} width={width} height={height} opacity={DEPTH_OPACITY} />
      )}
      {showLines && linesImage && (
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
      {shown &&
        step !== "reference" &&
        points.map((p, i) =>
          onPicture(p, shown) ? (
            <Group key={i} x={p.x * width} y={p.y * height} scaleX={1 / zoom} scaleY={1 / zoom}>
              <Circle radius={11} fill={PILL_BG} stroke="white" strokeWidth={2} />
              <Text
                text={String(i + 1)}
                fontFamily={OVERLAY_FONT_FAMILY}
                fontSize={12}
                fontStyle="bold"
                fill="white"
                width={22}
                height={22}
                offsetX={11}
                offsetY={11}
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
            {formatCameraDateTime(f.captured_at_local) || "No capture time"}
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
        {file ? (
          <AnnotationCanvas
            file={file}
            frameNumber={
              shownFrame !== null && shownFrame !== file.best_frame_number ? shownFrame : undefined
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
          />
        ) : (
          <Loader2 className="h-5 w-5 animate-spin text-white/60" />
        )}
      </div>
      <div className="flex shrink-0 items-center gap-3 text-sm">
        <div className="flex gap-1">
          <Button variant="ghost" size="icon" className="h-7 w-7" title="Previous (←)"
            onClick={() => go(index - 1)} disabled={index <= 0}>
            <ChevronLeft className="h-4 w-4" />
          </Button>
          <Button variant="ghost" size="icon" className="h-7 w-7" title="Next (→)"
            onClick={() => go(index + 1)} disabled={index >= list.length - 1}>
            <ChevronRight className="h-4 w-4" />
          </Button>
        </div>
        <Slider
          className="flex-1"
          aria-label="Picture"
          min={0}
          max={Math.max(1, list.length - 1)}
          disabled={list.length < 2}
          value={[Math.max(0, index)]}
          onValueChange={([to]) => go(to)}
        />
        <span className="shrink-0 text-xs text-muted-foreground">
          {index + 1} of {list.length}
          {item && `, ${formatCameraDateTime(item.captured_at_local) || "no capture time"}`}
          {shownFrame !== null && `, frame ${shownFrame}`}
        </span>
        {file?.file_type === "video" && (
          <div className="flex gap-1">
            <Button variant="outline" size="sm" className="h-7" title="Shift + ←"
              onClick={() => stepFrame(-1)}>
              Frame back
            </Button>
            <Button variant="outline" size="sm" className="h-7" title="Shift + →"
              onClick={() => stepFrame(1)}>
              Frame on
            </Button>
          </div>
        )}
      </div>
    </div>
  );

  const pointRows = (editable: boolean) =>
    points.map((p, i) => {
      const pointFit = editable ? undefined : fit?.points[i];
      const invalid = p.text !== "" && parsed[i] === null;
      return (
        <div key={i} className="flex items-center gap-2">
          <span className="w-4 font-semibold">{i + 1}</span>
          {/* Always there, also for a point on the picture on screen: a
              button some rows have and others lack reads as noise. */}
          <Button variant="ghost" size="icon" className="h-7 w-7" title="Go to its picture"
            onClick={() => {
              setStep("points");
              setShownPicture(p);
            }}>
            <ImageIcon className="h-4 w-4" />
          </Button>
          {editable ? (
            <Input
              className="h-8 w-16"
              inputMode="decimal"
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
            <span className="w-12 text-right">{p.text}</span>
          )}
          <span className="text-muted-foreground">m</span>
          <span className={`flex-1 text-xs ${i === worst && !editable ? "text-bad-ink font-semibold" : "text-muted-foreground"}`}>
            {pointFit &&
              `fit ${formatMetres(pointFit.fitted_m)}, off ${signed(pointFit.left_out_error_m)}`}
          </span>
          {editable && (
            <Button variant="ghost" size="icon" className="h-7 w-7" title="Remove this point"
              onClick={() => setPoints((prev) => prev.filter((_, j) => j !== i))}>
              <X className="h-4 w-4" />
            </Button>
          )}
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
      <DetailCard title="Deployment">
        <dl className="space-y-1.5">
          <Fact label="Folder">
            {deployment.folderPath ? <StartTruncatedPath path={deployment.folderPath} /> : "None"}
          </Fact>
          <Fact label="Site">{deployment.siteName}</Fact>
          <Fact label="Pictures">{files.length}</Fact>
          <Fact label="First">
            {formatCameraDateTime(dated[0]?.captured_at_local ?? null) || "No capture time"}
          </Fact>
          <Fact label="Last">
            {formatCameraDateTime(dated[dated.length - 1]?.captured_at_local ?? null) ||
              "No capture time"}
          </Fact>
          <Fact label="Period">{period}</Fact>
        </dl>
      </DetailCard>
    ),

    reference: (
      <>
        {pictureCard(item && <div>{item.empty ? "Empty" : "Not empty"}</div>)}
        <DetailCard title="Browse">
          <label className="flex items-center gap-2 text-xs">
            <Switch checked={onlyCandidates && anyCandidate} disabled={!anyCandidate}
              onCheckedChange={setOnlyCandidates} />
            Only empty pictures from around midday
          </label>
        </DetailCard>
      </>
    ),

    points: (
      <>
        {pictureCard()}
        <DetailCard title="Points">
          {points.length === 0 ? (
            <p className="text-sm text-muted-foreground">No points yet.</p>
          ) : (
            <div className="space-y-2 text-sm">{pointRows(true)}</div>
          )}
        </DetailCard>
      </>
    ),

    check: (
      <>
        {pictureCard()}
        <DetailCard title="Fit">
          <dl className="space-y-1.5">
            <Fact label="Expected error">
              {fit ? formatMetres(fit.expected_error_m) : "Not checked"}
            </Fact>
          </dl>
          {fit && <div className="mt-3 space-y-2 text-sm">{pointRows(false)}</div>}
          {/* A saved reference opens without the layers, and a Check that
              failed or was refused does not start again by itself. */}
          <Button variant="outline" size="sm" className="mt-3 w-full"
            disabled={!checkable || check.isPending || !!current?.result}
            onClick={() => input && runCheck(input)}>
            {current && !current.result ? "Show the lines and the depth" : "Check again"}
          </Button>
        </DetailCard>
        <DetailCard title="Layers">
          <div className="space-y-2">
            <label className="flex items-center gap-2 text-xs">
              <Switch checked={showLines} disabled={!pictures} onCheckedChange={setShowLines} />
              Distance lines, from your points
            </label>
            <label className="flex items-center gap-2 text-xs">
              <Switch checked={showDepth} disabled={!pictures} onCheckedChange={setShowDepth} />
              Depth as the model sees it, without metres
            </label>
          </div>
        </DetailCard>
      </>
    ),
  };

  const loading = stateQuery.isLoading || filesQuery.isLoading;

  return (
    <>
      <Dialog open onOpenChange={(open) => !open && requestClose()}>
        <DialogContent
          // The box itself holds the focus, so the keys work at once: it
          // needs no ring around the whole dialog for that.
          className="flex flex-col gap-4 outline-none"
          style={{ width: "95vw", height: "92vh", maxWidth: "95vw", maxHeight: "95vh" }}
          onOpenAutoFocus={(e) => e.preventDefault()}
        >
          {/* 1 and 2. What this is and for which deployment, and the steps. */}
          {/* The fixed frame, set off from the step under it by one line
              across the dialog, as the folder run sets off its step bar. */}
          <div className="-mx-6 grid shrink-0 grid-cols-[1fr_auto_1fr] items-center gap-4 border-b px-6 pb-4 pr-14">

            <DialogTitle className="truncate">
              Reference points
              <span className="ml-2 text-sm font-normal text-muted-foreground">{deployment.name}</span>
            </DialogTitle>
            <div className="w-[36rem] max-w-full">
              <StepBar
                steps={[...REFERENCE_STEPS]}
                current={step}
                reachable={REFERENCE_STEPS.length - 1}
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
              This deployment has no photos or videos.
            </p>
          ) : (
            <div className="flex min-h-0 flex-1 gap-1">
              {/* 4. The media. */}
              <div className="flex min-h-0 min-w-0 flex-1 flex-col">
                {step === "camera" ? collage : viewer}
              </div>
              {/* 5 and 6. The step's cards, and its one message under them. */}
              <div className="-mr-3 flex w-80 shrink-0 flex-col">
                <div className="scroll-shade min-h-0 flex-1 overflow-y-auto pb-3 [&>div:first-child]:mt-0">
                  {cards[step]}
                </div>
                {message && (
                  <div className="shrink-0 px-3">
                    <Callout variant={message.variant} size="compact" hideIcon={message.busy}>
                      {message.busy && (
                        <Loader2 className="mr-2 inline h-3.5 w-3.5 animate-spin align-[-2px]" />
                      )}
                      {message.text}
                    </Callout>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* 7. Back on the left, the one main action on the right. */}
          <div className="flex shrink-0 items-center gap-2">
            <Button variant="outline" disabled={stepIndex === 0}
              onClick={() => goToStep(STEP_IDS[stepIndex - 1])}>
              <ArrowLeft className="mr-2 h-4 w-4" />
              Back
            </Button>
            <span className="flex-1" />
            {step === "check" ? (
              <>
                <Button variant="outline" disabled={!canSave || !hasNext}
                  title={hasNext ? undefined : "This is the last deployment in the table"}
                  onClick={() => save.mutate(true)}>
                  Save and next deployment
                </Button>
                <Button disabled={!canSave} onClick={mainAction}>
                  {save.isPending ? "Saving..." : MAIN_ACTION.check}
                  <Kbd onPrimary>⏎</Kbd>
                </Button>
              </>
            ) : (
              <>
                {/* Step 1 is a question, so its buttons are the two answers:
                    split, or go on. */}
                {step === "camera" && (
                  <Button variant="outline" disabled={!onSplit}
                    title={onSplit ? undefined : "This deployment has no subfolders to split by"}
                    onClick={onSplit}>
                    <Scissors className="mr-2 h-4 w-4" />
                    Split this deployment
                  </Button>
                )}
                <Button onClick={mainAction}>
                  {MAIN_ACTION[step]}
                  <ArrowRight className="ml-2 h-4 w-4" />
                  <Kbd onPrimary>⏎</Kbd>
                </Button>
              </>
            )}
          </div>
        </DialogContent>
      </Dialog>

      <AlertDialog open={confirmClose} onOpenChange={setConfirmClose}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Close without saving?</AlertDialogTitle>
            <AlertDialogDescription>
              The changes to the reference points of {deployment.name} are not saved.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Keep editing</AlertDialogCancel>
            <AlertDialogAction onClick={() => onClose({ next: false })}>
              Close without saving
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>

      <ModelSetupDialog
        models={setup ? [setup] : null}
        onClose={(ready) => {
          setSetup(null);
          if (ready && input) runCheck(input);
        }}
      />
    </>
  );
}

/** One fact in a card: what it is on the left, its value on the right. */
function Fact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex justify-between gap-3 text-sm">
      <dt className="shrink-0 text-muted-foreground">{label}</dt>
      <dd className="min-w-0 truncate text-right">{children}</dd>
    </div>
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

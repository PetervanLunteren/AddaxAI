/**
 * The reference points of a deployment, for distance estimation, in four
 * steps. The top of the dialog says what the step is for, because people
 * read there first. Only the steps that work on a picture show one.
 *
 * 1. Camera: is this one camera at one position? The app cannot tell, so
 *    it shows pictures spread over the whole deployment and asks.
 * 2. Reference image: the empty picture of the scene every other picture
 *    is compared with. The app proposes one and says so; the user confirms
 *    it or picks another. Never chosen silently: every distance of the
 *    deployment depends on it.
 * 3. Points: spots at a known distance, each on its own picture.
 * 4. Check and save: the depth model fits the points. It starts by itself
 *    when the points or the reference image changed, and shows the
 *    reference image with the distance lines and the depth as colours.
 *    The fit is judged here, so it is saved here.
 *
 * The steps can be clicked in any order, because the work goes back and
 * forth: a weak fit sends the user back to the points. A step that lacks
 * something says what. A new reference opens on step 1, a saved one on
 * step 4.
 *
 * Save stores the points with the fit of the Check, so it is only offered
 * after a Check of exactly these points. Saving other points than the
 * saved ones empties the deployment's distances. Estimating is not done
 * here: it belongs to the Deployments page, for one deployment or for all.
 * The rules and the texts of the steps are in `lib/distance-reference.ts`.
 */

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight, Loader2, X } from "lucide-react";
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
  formatMetres,
  onPicture,
  parseMetres,
  referenceWarnings,
  sameReference,
  spreadOverTime,
  worstPoint,
  type ReferenceStep,
} from "../../lib/distance-reference";
import { steppedFrame } from "../../lib/track-utils";
import { ModelSetupDialog } from "../models/ModelSetupDialog";
import { Button } from "../ui/button";
import { Callout } from "../ui/callout";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "../ui/dialog";
import { Input } from "../ui/input";
import { Slider } from "../ui/slider";
import { StepBar } from "../ui/step-bar";
import { Switch } from "../ui/switch";
import { AnnotationCanvas } from "../verify/AnnotationCanvas";
import { FrameThumbnail } from "../verify/FrameThumbnail";

/** How the dialog closed: `next` after "Save and next deployment". */
type OnClose = (result: { next: boolean }) => void;

interface DistanceReferenceDialogProps {
  deploymentId: string | null;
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

const STEP_IDS = REFERENCE_STEPS.map((s) => s.id);
/** The steps that work on one picture: the viewer and its browsing. */
const PICTURE_STEPS: ReferenceStep[] = ["reference", "points", "check"];
/** How strongly the depth colours lie over the reference image. */
const DEPTH_OPACITY = 0.5;
const noop = () => {};

export function DistanceReferenceDialog({ deploymentId, ...rest }: DistanceReferenceDialogProps) {
  if (deploymentId === null) return null;
  // Keyed, so every opening starts from what is saved.
  return <ReferenceEditor key={deploymentId} deploymentId={deploymentId} {...rest} />;
}

function ReferenceEditor({
  deploymentId,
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

  // The draft, filled once from what is saved or proposed.
  const [step, setStep] = useState<ReferenceStep>("camera");
  const [reference, setReference] = useState<DistancePicture | null>(null);
  const [points, setPoints] = useState<DraftPoint[]>([]);
  const [checked, setChecked] = useState<Checked | null>(null);
  // The picture in the viewer: a file and, for a video, a frame.
  const [shownPicture, setShownPicture] = useState<DistancePicture | null>(null);
  const [initialised, setInitialised] = useState(false);
  useEffect(() => {
    const state = stateQuery.data;
    if (!state || initialised) return;
    const saved = state.reference;
    const start = saved?.reference ?? state.proposed;
    setReference(start);
    setShownPicture(start);
    setPoints(
      (saved?.points ?? []).map(({ distance_m, ...p }) => ({ ...p, text: String(distance_m) })),
    );
    if (saved) {
      setChecked({ input: saved, fit: saved.fit, result: null });
      setStep("check");
    }
    setInitialised(true);
  }, [stateQuery.data, initialised]);

  // Step 2 browses the empty pictures unless the user asks for all.
  const [onlyEmpty, setOnlyEmpty] = useState(true);
  const list = useMemo(
    () => browsable(files, step === "reference" && onlyEmpty && anyEmpty, reference?.file_id),
    [files, step, onlyEmpty, anyEmpty, reference],
  );
  const index = list.findIndex((f) => f.id === shownPicture?.file_id);
  const item = index === -1 ? undefined : list[index];
  // A picture the list does not hold (the switch went on): back to the
  // reference image, which it always holds.
  useEffect(() => {
    if (initialised && shownPicture && index === -1 && reference) setShownPicture(reference);
  }, [initialised, shownPicture, index, reference]);

  const onPictureStep = PICTURE_STEPS.includes(step);
  const fileQuery = useQuery({
    ...fileQueryOptions(item?.id ?? ""),
    enabled: !!item && onPictureStep,
  });
  const file = fileQuery.data?.id === item?.id ? fileQuery.data : undefined;
  // A video opens at its cover frame.
  const shownFrame =
    file?.file_type === "video" ? (shownPicture?.frame ?? file.best_frame_number ?? 0) : null;
  const shown: DistancePicture | null = file ? { file_id: file.id, frame: shownFrame } : null;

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

  // Every picture step is about the reference image or starts on it.
  const goToStep = useCallback(
    (to: ReferenceStep) => {
      setStep(to);
      if (reference) setShownPicture(reference);
    },
    [reference],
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
  // What a Check still needs, or null when the points can go.
  const missing =
    points.length < MIN_POINTS
      ? `Add at least ${MIN_POINTS} points first.`
      : !input
        ? "Give every point a distance from 1 to 25 m first."
        : null;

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

  // On the Check step a Check starts by itself for points it has not seen.
  useEffect(() => {
    if (step !== "check" || !checkable || !input || current || check.isPending) return;
    if (attempted && sameReference(attempted, input)) return;
    runCheck(input);
  }, [step, checkable, input, current, check.isPending, attempted, runCheck]);

  // Saving or removing points can empty distances, which the status on
  // the Deployments page counts.
  const invalidate = () => {
    void queryClient.invalidateQueries({ queryKey: ["distance-reference", deploymentId] });
    void queryClient.invalidateQueries({ queryKey: ["deployment-stats"] });
  };
  // The variable says whether to go on to the next deployment.
  const save = useMutation<void, Error, boolean>({
    mutationFn: () => distanceApi.save(deploymentId, { ...input!, fit: fit! }),
    onSuccess: (_, next) => {
      invalidate();
      toast.success("Reference points saved");
      onClose({ next });
    },
    onError: (err) => toast.error("Could not save the reference points", {
      description: err instanceof Error ? err.message : String(err),
    }),
  });
  const remove = useMutation({
    mutationFn: () => distanceApi.remove(deploymentId),
    onSuccess: () => {
      invalidate();
      toast.success("Reference points removed");
      onClose({ next: false });
    },
    onError: (err) => toast.error("Could not remove the reference points", {
      description: err instanceof Error ? err.message : String(err),
    }),
  });

  const [newPoint, setNewPoint] = useState<number | null>(null);
  const addPoint = (x: number, y: number) => {
    if (!shown || step !== "points") return;
    setNewPoint(points.length);
    setPoints((prev) => [...prev, { ...shown, x, y, text: "" }]);
  };

  useEffect(() => {
    if (!onPictureStep) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      e.preventDefault();
      const dir = e.key === "ArrowRight" ? 1 : -1;
      if (e.shiftKey) stepFrame(dir);
      else go(index + dir);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onPictureStep, go, stepFrame, index]);

  // Two layers over the reference image, for the eye only: the model's
  // own depth as colours, and the distance lines from the points.
  const [showDepth, setShowDepth] = useState(true);
  const [showLines, setShowLines] = useState(true);
  const onReference = !!(shown && reference && onPicture(reference, shown));
  // The lines and the depth colours belong to the Check step.
  const pictures = step === "check" && onReference ? (current?.result ?? null) : null;
  const depthImage = useLoadedImage(pictures?.depth_picture ?? null);
  const linesImage = useLoadedImage(pictures?.lines_picture ?? null);
  const saved = stateQuery.data?.reference ?? null;
  const referenceFile = files.find((f) => f.id === reference?.file_id);
  const proposed = stateQuery.data?.proposed ?? null;
  const overview = useMemo(() => spreadOverTime(files, OVERVIEW_PICTURES), [files]);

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

  // The viewer of the picture steps: the picture, and under it where it
  // is in the deployment with the ways to move.
  const viewer = (
    <div className="flex min-h-0 min-w-0 flex-1 flex-col gap-2">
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
  const withViewer = (panel: ReactNode) => (
    <div className="flex min-h-0 flex-1 gap-4">
      {viewer}
      <div className="w-80 shrink-0 space-y-3 overflow-y-auto text-sm">{panel}</div>
    </div>
  );

  const referenceIsEmptyWarning = referenceFile && !referenceFile.empty && (
    <Callout variant="warning" size="compact">
      {anyEmpty
        ? "The reference image shows an animal, a person or a vehicle. Pick an empty picture if you can."
        : "This deployment has no empty picture. Pick the one with the least in front of the scene."}
    </Callout>
  );
  const warnings = (withFit: boolean) =>
    input &&
    referenceWarnings(input.points, withFit ? fit : null).map((w) => (
      <Callout key={w} variant="warning" size="compact">{w}</Callout>
    ));

  const pointRows = (editable: boolean) =>
    points.map((p, i) => {
      const pointFit = editable ? undefined : fit?.points[i];
      const invalid = p.text !== "" && parsed[i] === null;
      return (
        <div key={i} className="flex items-center gap-2">
          <button type="button" title="Go to this point"
            className="w-6 text-left font-semibold text-primary-ink"
            onClick={() => {
              setStep("points");
              setShownPicture(p);
            }}>
            {i + 1}
          </button>
          {editable ? (
            <Input
              className="h-8 w-16"
              inputMode="decimal"
              value={p.text}
              autoFocus={i === newPoint}
              aria-invalid={invalid}
              onFocus={() => setNewPoint(null)}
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
            {invalid
              ? "1 to 25 m"
              : pointFit
                ? `fit ${formatMetres(pointFit.fitted_m)}, off ${signed(pointFit.left_out_error_m)}`
                : ""}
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

  const body: Record<ReferenceStep, ReactNode> = {
    camera: (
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
    ),

    reference: withViewer(
      <>
        {reference && proposed && onPicture(reference, proposed) && referenceFile?.empty && (
          <p className="text-xs text-muted-foreground">
            Proposed by AddaxAI: an empty picture near the middle of the deployment, from
            around midday when there is one.
          </p>
        )}
        {referenceIsEmptyWarning}
        {anyEmpty && (
          <label className="flex items-center gap-2 text-xs">
            <Switch checked={onlyEmpty} onCheckedChange={setOnlyEmpty} />
            Only empty pictures
          </label>
        )}
        <Button variant="outline" size="sm" className="w-full" disabled={!shown || onReference}
          onClick={() => shown && setReference(shown)}>
          {onReference ? "This is the reference image" : "Use this picture"}
        </Button>
        {reference && !onReference && (
          <button type="button" className="text-xs text-primary-ink underline underline-offset-4"
            onClick={() => setShownPicture(reference)}>
            Back to the reference image
          </button>
        )}
      </>,
    ),

    points: withViewer(
      <>
        {points.length === 0 && <p className="text-muted-foreground">No points yet.</p>}
        <div className="space-y-2">{pointRows(true)}</div>
        {warnings(false)}
      </>,
    ),

    check: withViewer(
      <>
        {missing ? (
          <p className="text-muted-foreground">{missing}</p>
        ) : check.isPending ? (
          <p className="flex items-center gap-2 text-muted-foreground">
            <Loader2 className="h-4 w-4 animate-spin" />
            {checkProgressText(progress)}
          </p>
        ) : fit ? (
          <p>
            Expected error: <span className="font-semibold">{formatMetres(fit.expected_error_m)}</span>
            <span className="block text-xs text-muted-foreground">
              How far off a point is on average when the other points have to predict it.
              The worst point is marked.
            </span>
          </p>
        ) : (
          <p className="text-muted-foreground">The points are not checked yet.</p>
        )}
        {checkError && <Callout variant="error" size="compact">{checkError}</Callout>}
        {fit && <div className="space-y-2">{pointRows(false)}</div>}
        {fit && warnings(true)}
        {fit && referenceIsEmptyWarning}
        {pictures && (
          <>
            <label className="flex items-center gap-2 text-xs">
              <Switch checked={showLines} onCheckedChange={setShowLines} />
              Distance lines
            </label>
            <label className="flex items-center gap-2 text-xs">
              <Switch checked={showDepth} onCheckedChange={setShowDepth} />
              Depth
            </label>
            <p className="text-xs text-muted-foreground">
              White lines are distances from your points: 1 m apart up to 10 m, then 15,
              20 and 25 m. Colours show the depth the model sees, red near and blue far,
              without metres. Beyond 25 m no distances are estimated.
            </p>
          </>
        )}
        {/* A saved reference opens without the pictures, and a Check that
            failed or was refused does not start again by itself. */}
        {checkable && !check.isPending && !current?.result && (
          <Button variant="outline" size="sm" className="w-full"
            onClick={() => input && runCheck(input)}>
            {current ? "Show the lines and the depth" : "Check the points"}
          </Button>
        )}
        <p className="text-xs text-muted-foreground">
          Saving changed points removes the distances of this deployment, so they are
          estimated again with the new points.
        </p>
      </>,
    ),

  };

  const back = stepIndex > 0 && (
    <Button variant="outline" onClick={() => goToStep(STEP_IDS[stepIndex - 1])}>
      Back
    </Button>
  );
  const footer =
    step === "check" ? (
      <>
        {back}
        {saved && (
          <Button variant="ghost" className="text-destructive hover:text-destructive"
            disabled={remove.isPending} onClick={() => remove.mutate()}>
            Remove the reference points
          </Button>
        )}
        <span className="flex-1" />
        <Button variant="outline" disabled={!fit || !hasNext || save.isPending}
          title={hasNext ? undefined : "This is the last deployment in the table"}
          onClick={() => save.mutate(true)}>
          {save.isPending && save.variables ? "Saving..." : "Save and next deployment"}
        </Button>
        <Button disabled={!fit || save.isPending} onClick={() => save.mutate(false)}>
          {save.isPending && !save.variables ? "Saving..." : "Save"}
        </Button>
      </>
    ) : (
      <>
        {back}
        <span className="flex-1" />
        <Button onClick={() => goToStep(STEP_IDS[stepIndex + 1])}>
          {step === "camera" ? "This is one camera" : "Next"}
        </Button>
      </>
    );

  const loading = stateQuery.isLoading || filesQuery.isLoading;

  return (
    <>
      <Dialog open onOpenChange={(open) => !open && onClose({ next: false })}>
        <DialogContent
          className="flex flex-col gap-4"
          style={{ width: "95vw", height: "92vh", maxWidth: "95vw", maxHeight: "95vh" }}
          onOpenAutoFocus={(e) => e.preventDefault()}
        >
          <StepBar
            steps={[...REFERENCE_STEPS]}
            current={step}
            reachable={REFERENCE_STEPS.length - 1}
            onStepClick={goToStep}
          />
          <div className="shrink-0 space-y-1">
            <DialogTitle>{stepInfo.heading}</DialogTitle>
            <DialogDescription>
              {stepInfo.text}
              {step === "camera" && onSplit && (
                <>
                  {" "}
                  <button type="button" className="text-primary-ink underline underline-offset-4"
                    onClick={onSplit}>
                    Split this deployment
                  </button>
                </>
              )}
            </DialogDescription>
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
            body[step]
          )}
          <div className="flex shrink-0 items-center gap-2">{footer}</div>
        </DialogContent>
      </Dialog>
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

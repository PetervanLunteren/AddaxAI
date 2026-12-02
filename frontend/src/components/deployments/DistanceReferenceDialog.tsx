/**
 * The reference points of a deployment, for distance estimation, in four
 * steps. The picture stays on the left; the panel on the right is the step.
 *
 * 1. Camera: is this one camera at one position? The app cannot tell.
 * 2. Reference image: the empty picture of the scene every other picture
 *    is compared with. The app proposes one and says so; the user confirms
 *    it or picks another. Never chosen silently: every distance of the
 *    deployment depends on it.
 * 3. Points: spots at a known distance, each on its own picture.
 * 4. Check and save: Check runs the depth model and returns the fit. It
 *    starts by itself when the points or the reference image changed.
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
 * The rules are in `lib/distance-reference.ts` and the backend.
 */

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight, Loader2, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { Circle, Group, Image as KonvaImage, Text } from "react-konva";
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
  REFERENCE_STEPS,
  browsable,
  checkProgressText,
  formatMetres,
  onPicture,
  parseMetres,
  referenceWarnings,
  sameReference,
  worstPoint,
  type ReferenceStep,
} from "../../lib/distance-reference";
import { steppedFrame } from "../../lib/track-utils";
import { ModelSetupDialog } from "../models/ModelSetupDialog";
import { Button } from "../ui/button";
import { Callout } from "../ui/callout";
import { Input } from "../ui/input";
import { Slider } from "../ui/slider";
import { StepBar } from "../ui/step-bar";
import { Switch } from "../ui/switch";
import { AnnotationCanvas } from "../verify/AnnotationCanvas";
import { DetailCard, VerifyDetailShell } from "../verify/VerifyDetailShell";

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
  // The picture on screen: a file and, for a video, a frame.
  const [shownPicture, setShownPicture] = useState<DistancePicture | null>(null);
  const [initialised, setInitialised] = useState(false);
  useEffect(() => {
    const state = stateQuery.data;
    if (!state || !filesQuery.data || initialised) return;
    const saved = state.reference;
    const start = saved?.reference ?? state.proposed;
    setReference(start);
    setPoints(
      (saved?.points ?? []).map(({ distance_m, ...p }) => ({ ...p, text: String(distance_m) })),
    );
    if (saved) {
      setChecked({ input: saved, fit: saved.fit, result: null });
      setStep("check");
      setShownPicture(start);
    } else if (filesQuery.data.length > 0) {
      // Step 1 looks at the deployment from its start.
      setShownPicture({ file_id: filesQuery.data[0].id, frame: null });
    }
    setInitialised(true);
  }, [stateQuery.data, filesQuery.data, initialised]);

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

  const fileQuery = useQuery({ ...fileQueryOptions(item?.id ?? ""), enabled: !!item });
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

  // Every step but the first is about the reference image or starts on it.
  const goToStep = useCallback(
    (to: ReferenceStep) => {
      setStep(to);
      if (to === "camera") {
        if (files.length > 0) setShownPicture({ file_id: files[0].id, frame: null });
      } else if (reference) {
        setShownPicture(reference);
      }
    },
    [files, reference],
  );
  const stepIndex = STEP_IDS.indexOf(step);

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
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault();
        const dir = e.key === "ArrowRight" ? 1 : -1;
        if (e.shiftKey) stepFrame(dir);
        else go(index + dir);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [go, stepFrame, index]);

  const [showDepth, setShowDepth] = useState(false);
  const onReference = !!(shown && reference && onPicture(reference, shown));
  // The lines and the depth picture belong to the last step.
  const pictures = step === "check" && onReference ? (current?.result ?? null) : null;
  const depthImage = useLoadedImage(pictures?.depth_picture ?? null);
  const linesImage = useLoadedImage(pictures?.lines_picture ?? null);
  const saved = stateQuery.data?.reference ?? null;
  const referenceFile = files.find((f) => f.id === reference?.file_id);
  const proposed = stateQuery.data?.proposed ?? null;

  const overlay = ({ width, height, zoom }: { width: number; height: number; zoom: number }) => (
    <>
      {showDepth && depthImage && (
        <KonvaImage image={depthImage} width={width} height={height} opacity={0.65} />
      )}
      {linesImage && <KonvaImage image={linesImage} width={width} height={height} />}
      {shown &&
        (step === "points" || step === "check") &&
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

  const loading = stateQuery.isLoading || filesQuery.isLoading;
  const image = loading ? (
    <Loader2 className="h-5 w-5 animate-spin text-white/60" />
  ) : files.length === 0 ? (
    <p className="text-sm text-white/60">This deployment has no photos or videos.</p>
  ) : file ? (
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
  );

  // Where the viewer is, and the ways to move: under the picture in
  // every step.
  const browse = list.length > 0 && (
    <div className="flex items-center gap-3 text-sm">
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
  );

  const cameraStep = (
    <DetailCard title="One camera at one position">
      <div className="space-y-3 text-sm">
        <p>
          Distance estimation only works when this deployment is one camera at one
          position. If it holds several cameras, or the camera was moved, the distances
          will be wrong.{" "}
          {onSplit ? (
            <button type="button" className="text-primary-ink underline underline-offset-4"
              onClick={onSplit}>
              Split the deployment first.
            </button>
          ) : (
            "Split the deployment first."
          )}
        </p>
        <p className="text-xs text-muted-foreground">
          Drag the slider under the picture to see whether the view stays the same from
          the first picture to the last.
        </p>
      </div>
    </DetailCard>
  );

  const referenceStep = (
    <DetailCard title="Reference image">
      <div className="space-y-3 text-sm">
        <p>
          Every picture of this deployment is compared with this one. It should show the
          scene with nothing in front of it: no animal, no person, no fog.
        </p>
        {reference && proposed && onPicture(reference, proposed) && referenceFile?.empty && (
          <p className="text-xs text-muted-foreground">
            Proposed by AddaxAI: an empty picture near the middle of the deployment, from
            around midday when there is one.
          </p>
        )}
        {referenceFile && !referenceFile.empty && (
          <Callout variant="warning" size="compact">
            {anyEmpty
              ? "The reference image shows an animal, a person or a vehicle. Pick an empty picture if you can."
              : "This deployment has no empty picture. Pick the one with the least in front of the scene."}
          </Callout>
        )}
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
      </div>
    </DetailCard>
  );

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

  const pointsStep = (
    <DetailCard title="Reference points">
      <div className="space-y-2 text-sm">
        <p className="text-xs text-muted-foreground">
          Click the picture where you know the distance, then type the metres. Put the
          points on the ground where animals walk, from about 2 to 20 m. Points can sit
          on different pictures, such as a person standing at 5 m and then at 10 m.
        </p>
        {points.length === 0 && <p className="text-muted-foreground">No points yet.</p>}
        {pointRows(true)}
        {input &&
          referenceWarnings(input.points, null).map((w) => (
            <Callout key={w} variant="warning" size="compact">{w}</Callout>
          ))}
      </div>
    </DetailCard>
  );

  const missing =
    points.length < MIN_POINTS
      ? `Add at least ${MIN_POINTS} points first.`
      : !input
        ? "Give every point a distance from 1 to 25 m first."
        : null;

  const checkStep = (
    <DetailCard title="Fit">
      <div className="space-y-3 text-sm">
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
        {fit && pointRows(false)}
        {fit &&
          input &&
          referenceWarnings(input.points, fit).map((w) => (
            <Callout key={w} variant="warning" size="compact">{w}</Callout>
          ))}
        {pictures && (
          <>
            <div className="flex flex-wrap gap-3">
              {pictures.lines.map((line) => (
                <span key={line.distance_m} className="flex items-center gap-1.5 text-xs">
                  <span className="inline-block h-1 w-4 rounded" style={{ background: line.colour }} />
                  {line.distance_m} m
                </span>
              ))}
            </div>
            <label className="flex items-center gap-2 text-xs">
              <Switch checked={showDepth} onCheckedChange={setShowDepth} />
              Show the depth picture (red is near, blue is far)
            </label>
          </>
        )}
        {/* A saved reference opens without the pictures, and a Check that
            failed or was refused does not start again by itself. */}
        {checkable && !check.isPending && !current?.result && (
          <Button variant="outline" size="sm" className="w-full"
            onClick={() => input && runCheck(input)}>
            {current ? "Show the distance lines" : "Check the points"}
          </Button>
        )}
      </div>
    </DetailCard>
  );

  const back = stepIndex > 0 && (
    <Button variant="outline" onClick={() => goToStep(STEP_IDS[stepIndex - 1])}>
      Back
    </Button>
  );
  const next = (label: string) => (
    <Button className="flex-1" onClick={() => goToStep(STEP_IDS[stepIndex + 1])}>
      {label}
    </Button>
  );
  const actions =
    step === "check" ? (
      <div className="space-y-2">
        <div className="flex gap-2">
          {back}
          <Button className="flex-1" disabled={!fit || save.isPending}
            onClick={() => save.mutate(false)}>
            {save.isPending && !save.variables ? "Saving..." : "Save"}
          </Button>
        </div>
        <Button className="w-full" variant="outline" disabled={!fit || !hasNext || save.isPending}
          title={hasNext ? undefined : "This is the last deployment in the table"}
          onClick={() => save.mutate(true)}>
          {save.isPending && save.variables ? "Saving..." : "Save and next deployment"}
        </Button>
        {saved && (
          <Button variant="ghost" className="w-full text-destructive hover:text-destructive"
            disabled={remove.isPending} onClick={() => remove.mutate()}>
            Remove the reference points
          </Button>
        )}
        <p className="text-xs text-muted-foreground">
          Saving changed points removes the distances of this deployment.
        </p>
      </div>
    ) : (
      <div className="flex gap-2">
        {back}
        {next(step === "camera" ? "This is one camera" : "Next")}
      </div>
    );

  return (
    <>
      <VerifyDetailShell
        open
        onOpenChange={(open) => !open && onClose({ next: false })}
        title="Reference points"
        width="95vw"
        height="92vh"
        header={
          <StepBar
            steps={[...REFERENCE_STEPS]}
            current={step}
            reachable={REFERENCE_STEPS.length - 1}
            onStepClick={goToStep}
          />
        }
        image={image}
        imageFooter={browse}
        details={
          step === "camera"
            ? cameraStep
            : step === "reference"
              ? referenceStep
              : step === "points"
                ? pointsStep
                : checkStep
        }
        actions={actions}
      />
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

/**
 * The reference points of a deployment, for distance estimation.
 *
 * The user steps through the deployment's photos and video frames, clicks
 * spots at a known distance and types the metres, picks the reference
 * frame (an empty picture of the scene, proposed by the app) and presses
 * Check. Check runs the depth model and returns the fit: per point the
 * fitted distance and the error when the other points predict it, one
 * expected error, and two pictures of the reference frame (the depth as
 * colours, and lines at 5, 10 and 15 m). Save stores the points with the
 * fit of the Check, so it is only offered after a Check of exactly these
 * points; "Save and estimate distances" then asks the caller to start a
 * run. Saving other points than the saved ones empties the deployment's
 * distances. The rules are in `lib/distance-reference.ts` and the backend.
 */

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight, Loader2, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { Circle, Group, Image as KonvaImage, Text } from "react-konva";
import { toast } from "sonner";

import { distanceApi, modelSetupRequired, type ModelSetupRequest } from "../../api/distance";
import { fileQueryOptions } from "../../api/files";
import type {
  DistanceCheckResponse,
  DistanceFileFilter,
  DistanceFit,
  DistancePicture,
  DistanceReferenceInput,
} from "../../api/types";
import { formatCameraDateTime } from "../../lib/datetime";
import { OVERLAY_FONT_FAMILY, PILL_BG } from "../../lib/detection-overlay";
import {
  MIN_POINTS,
  dayJumps,
  formatMetres,
  onPicture,
  parseMetres,
  referenceWarnings,
  sameReference,
  worstPoint,
} from "../../lib/distance-reference";
import { steppedFrame } from "../../lib/track-utils";
import { ModelSetupDialog } from "../models/ModelSetupDialog";
import { Button } from "../ui/button";
import { Callout } from "../ui/callout";
import { Input } from "../ui/input";
import { SegmentedControl } from "../ui/segmented-control";
import { Switch } from "../ui/switch";
import { AnnotationCanvas } from "../verify/AnnotationCanvas";
import { DetailCard, VerifyDetailShell } from "../verify/VerifyDetailShell";

/** How the dialog closed: `estimate` after "Save and estimate distances". */
type OnClose = (result: { estimate: boolean }) => void;

interface DistanceReferenceDialogProps {
  deploymentId: string | null;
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

const FILTERS = [
  { value: "all", title: "All photos and videos", label: "All" },
  { value: "people", title: "Files with a person, such as setup photos", label: "With people" },
  { value: "empty", title: "Files the analysis found nothing on", label: "Empty" },
];

const noop = () => {};

export function DistanceReferenceDialog({ deploymentId, onClose }: DistanceReferenceDialogProps) {
  if (deploymentId === null) return null;
  // Keyed, so every opening starts from what is saved.
  return <ReferenceEditor key={deploymentId} deploymentId={deploymentId} onClose={onClose} />;
}

function ReferenceEditor({ deploymentId, onClose }: { deploymentId: string; onClose: OnClose }) {
  const queryClient = useQueryClient();
  const stateQuery = useQuery({
    queryKey: ["distance-reference", deploymentId],
    queryFn: () => distanceApi.getReference(deploymentId),
  });
  const [filter, setFilter] = useState<DistanceFileFilter>("all");
  const filesQuery = useQuery({
    queryKey: ["distance-reference", deploymentId, "files", filter],
    queryFn: () => distanceApi.listFiles(deploymentId, filter),
  });
  const files = useMemo(() => filesQuery.data ?? [], [filesQuery.data]);

  // The draft, filled once from what is saved or proposed.
  const [reference, setReference] = useState<DistancePicture | null>(null);
  const [points, setPoints] = useState<DraftPoint[]>([]);
  const [checked, setChecked] = useState<Checked | null>(null);
  const [initialised, setInitialised] = useState(false);
  useEffect(() => {
    const state = stateQuery.data;
    if (!state || initialised) return;
    const saved = state.reference;
    setReference(saved?.reference ?? state.proposed);
    setPoints(
      (saved?.points ?? []).map(({ distance_m, ...p }) => ({ ...p, text: String(distance_m) })),
    );
    if (saved) setChecked({ input: saved, fit: saved.fit, result: null });
    setTarget(saved?.reference ?? state.proposed);
    setInitialised(true);
  }, [stateQuery.data, initialised]);

  // Where the viewer is: a file of the list and, for a video, a frame.
  const [index, setIndex] = useState(0);
  const [frame, setFrame] = useState<number | null>(null);
  // A picture to go to once the list holds it.
  const [target, setTarget] = useState<DistancePicture | null>(null);
  const item = files[Math.min(index, files.length - 1)];
  const fileQuery = useQuery({ ...fileQueryOptions(item?.id ?? ""), enabled: !!item });
  const file = fileQuery.data?.id === item?.id ? fileQuery.data : undefined;

  useEffect(() => {
    if (!target || !filesQuery.data) return;
    const found = files.findIndex((f) => f.id === target.file_id);
    if (found === -1) {
      if (filter !== "all") setFilter("all");
      else setTarget(null);
      return;
    }
    setIndex(found);
    setFrame(target.frame);
    setTarget(null);
  }, [target, files, filesQuery.data, filter]);

  // A video opens at its cover frame.
  const shownFrame =
    file?.file_type === "video" ? (frame ?? file.best_frame_number ?? 0) : null;
  const shown: DistancePicture | null = file ? { file_id: file.id, frame: shownFrame } : null;

  const go = useCallback(
    (to: number) => {
      if (files.length === 0) return;
      setIndex(Math.max(0, Math.min(files.length - 1, to)));
      setFrame(null);
    },
    [files.length],
  );
  const stepFrame = useCallback(
    (dir: 1 | -1) => {
      if (!file || file.file_type !== "video" || shownFrame === null) return;
      setFrame(steppedFrame(file, shownFrame, dir));
    },
    [file, shownFrame],
  );

  useEffect(() => {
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
  }, [go, stepFrame, index]);

  // What would be checked or saved now, or null while a distance is not
  // a number the method can use.
  const parsed = points.map((p) => parseMetres(p.text));
  const input: DistanceReferenceInput | null =
    reference && parsed.every((m) => m !== null)
      ? {
          reference,
          points: points.map(({ text: _text, ...p }, i) => ({ ...p, distance_m: parsed[i]! })),
        }
      : null;
  const current = checked && input && sameReference(checked.input, input) ? checked : null;
  const fit = current?.fit ?? null;
  const worst = worstPoint(fit);
  const warnings = input ? referenceWarnings(input.points, fit) : [];

  const [checkError, setCheckError] = useState<string | null>(null);
  const [setup, setSetup] = useState<ModelSetupRequest | null>(null);
  const check = useMutation({
    mutationFn: (body: DistanceReferenceInput) => distanceApi.check(deploymentId, body),
    onMutate: () => setCheckError(null),
    onSuccess: (result, body) => setChecked({ input: body, fit: result.fit, result }),
    onError: (err) => {
      const request = modelSetupRequired(err);
      if (request) setSetup(request);
      else setCheckError(err instanceof Error ? err.message : String(err));
    },
  });

  // Saving or removing points can empty distances, which the status on
  // the Deployments page counts.
  const invalidate = () => {
    void queryClient.invalidateQueries({ queryKey: ["distance-reference", deploymentId] });
    void queryClient.invalidateQueries({ queryKey: ["deployment-stats"] });
  };
  // The variable says whether to estimate after saving; `onSuccess` reads it.
  const save = useMutation<void, Error, boolean>({
    mutationFn: () => distanceApi.save(deploymentId, { ...input!, fit: fit! }),
    onSuccess: (_, estimate) => {
      invalidate();
      toast.success("Reference points saved");
      onClose({ estimate });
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
      onClose({ estimate: false });
    },
    onError: (err) => toast.error("Could not remove the reference points", {
      description: err instanceof Error ? err.message : String(err),
    }),
  });

  const [newPoint, setNewPoint] = useState<number | null>(null);
  const addPoint = (x: number, y: number) => {
    if (!shown) return;
    setNewPoint(points.length);
    setPoints((prev) => [...prev, { ...shown, x, y, text: "" }]);
  };

  const [showDepth, setShowDepth] = useState(false);
  const pictures = current?.result && shown && onPicture(current.input.reference, shown)
    ? current.result
    : null;
  const depthImage = useLoadedImage(pictures?.depth_picture ?? null);
  const linesImage = useLoadedImage(pictures?.lines_picture ?? null);
  const onReferenceFrame = !!(shown && reference && onPicture(reference, shown));
  const saved = stateQuery.data?.reference ?? null;
  const jumps = dayJumps(files);

  const overlay = ({ width, height, zoom }: { width: number; height: number; zoom: number }) => (
    <>
      {showDepth && depthImage && (
        <KonvaImage image={depthImage} width={width} height={height} opacity={0.65} />
      )}
      {linesImage && <KonvaImage image={linesImage} width={width} height={height} />}
      {shown &&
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
    <p className="text-sm text-white/60">No files in this view.</p>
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

  const details = (
    <>
      <DetailCard title="Photos">
        <div className="space-y-3 text-sm">
          <div className="flex items-center justify-between">
            <span className="text-muted-foreground">
              {files.length > 0 ? `${index + 1} of ${files.length}` : "None"}
            </span>
            <div className="flex gap-1">
              <Button variant="ghost" size="icon" className="h-7 w-7" title="Previous (←)"
                onClick={() => go(index - 1)} disabled={index === 0}>
                <ChevronLeft className="h-4 w-4" />
              </Button>
              <Button variant="ghost" size="icon" className="h-7 w-7" title="Next (→)"
                onClick={() => go(index + 1)} disabled={index >= files.length - 1}>
                <ChevronRight className="h-4 w-4" />
              </Button>
            </div>
          </div>
          {item && (
            <p className="text-muted-foreground">
              {formatCameraDateTime(item.captured_at_local) || "No capture time"}
              {shownFrame !== null && `, frame ${shownFrame}`}
            </p>
          )}
          {file?.file_type === "video" && (
            <div className="space-y-1">
              <div className="grid grid-cols-2 gap-2">
                <Button variant="outline" size="sm" className="h-7" onClick={() => stepFrame(-1)}>
                  Frame back
                </Button>
                <Button variant="outline" size="sm" className="h-7" onClick={() => stepFrame(1)}>
                  Frame on
                </Button>
              </div>
              <p className="text-xs text-muted-foreground">Or Shift with the arrow keys.</p>
            </div>
          )}
          <SegmentedControl
            options={FILTERS}
            value={filter}
            onChange={(value) => {
              setFilter(value as DistanceFileFilter);
              setIndex(0);
              setFrame(null);
            }}
          />
          <div className="grid grid-cols-2 gap-2">
            <Button variant="outline" size="sm" onClick={() => go(jumps.first)}
              disabled={files.length === 0}>
              First day
            </Button>
            <Button variant="outline" size="sm" onClick={() => go(jumps.last)}
              disabled={files.length === 0}>
              Last day
            </Button>
          </div>
          <Button variant="outline" size="sm" className="w-full" disabled={!shown || onReferenceFrame}
            onClick={() => shown && setReference(shown)}>
            {onReferenceFrame ? "This is the reference frame" : "Use as reference frame"}
          </Button>
          {reference && !onReferenceFrame && (
            <button type="button" className="text-xs text-primary-ink underline underline-offset-4"
              onClick={() => setTarget(reference)}>
              Go to the reference frame
            </button>
          )}
        </div>
      </DetailCard>

      <DetailCard title="Reference points">
        <div className="space-y-2 text-sm">
          <p className="text-xs text-muted-foreground">
            Click the photo where you know the distance, then type the metres. Put the
            points on the ground where animals walk, from about 2 to 20 m.
          </p>
          {points.length === 0 && <p className="text-muted-foreground">No points yet.</p>}
          {points.map((p, i) => {
            const pointFit = fit?.points[i];
            const invalid = p.text !== "" && parsed[i] === null;
            return (
              <div key={i} className="flex items-center gap-2">
                <button type="button" title="Go to this point"
                  className="w-6 text-left font-semibold text-primary-ink"
                  onClick={() => setTarget(p)}>
                  {i + 1}
                </button>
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
                <span className="text-muted-foreground">m</span>
                <span className={`flex-1 text-xs ${i === worst ? "text-bad-ink font-semibold" : "text-muted-foreground"}`}>
                  {invalid
                    ? "1 to 25 m"
                    : pointFit
                      ? `fit ${formatMetres(pointFit.fitted_m)}, off ${signed(pointFit.left_out_error_m)}`
                      : ""}
                </span>
                <Button variant="ghost" size="icon" className="h-7 w-7" title="Remove this point"
                  onClick={() => setPoints((prev) => prev.filter((_, j) => j !== i))}>
                  <X className="h-4 w-4" />
                </Button>
              </div>
            );
          })}
        </div>
      </DetailCard>

      <DetailCard title="Fit">
        <div className="space-y-3 text-sm">
          {fit ? (
            <p>
              Expected error: <span className="font-semibold">{formatMetres(fit.expected_error_m)}</span>
              <span className="block text-xs text-muted-foreground">
                How far off a point is on average when the other points have to predict it.
                The worst point is marked.
              </span>
            </p>
          ) : (
            <p className="text-muted-foreground">
              {points.length < MIN_POINTS
                ? `Add at least ${MIN_POINTS} points, then check them.`
                : "Check the points to see how well they fit."}
            </p>
          )}
          {warnings.map((w) => (
            <Callout key={w} variant="warning" size="compact">{w}</Callout>
          ))}
          {checkError && <Callout variant="error" size="compact">{checkError}</Callout>}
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
          {current && !current.result && (
            <p className="text-xs text-muted-foreground">
              Check again to see the distance lines on the reference frame.
            </p>
          )}
        </div>
      </DetailCard>
    </>
  );

  const actions = (
    <div className="space-y-2">
      <Button className="w-full" variant="outline"
        disabled={!input || input.points.length < MIN_POINTS || check.isPending}
        onClick={() => input && check.mutate(input)}>
        {check.isPending && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
        {check.isPending ? "Checking..." : "Check"}
      </Button>
      <div className="flex gap-2">
        {saved && (
          <Button variant="ghost" className="text-destructive hover:text-destructive"
            disabled={remove.isPending} onClick={() => remove.mutate()}>
            Remove
          </Button>
        )}
        <Button className="flex-1" variant="outline" disabled={!fit || save.isPending}
          onClick={() => save.mutate(false)} title={fit ? undefined : "Check the points first"}>
          {save.isPending && !save.variables ? "Saving..." : "Save"}
        </Button>
      </div>
      <Button className="w-full" disabled={!fit || save.isPending} onClick={() => save.mutate(true)}
        title={fit ? undefined : "Check the points first"}>
        {save.isPending && save.variables ? "Saving..." : "Save and estimate distances"}
      </Button>
      <p className="text-xs text-muted-foreground">
        Saving changed points removes the distances of this deployment.
      </p>
    </div>
  );

  return (
    <>
      <VerifyDetailShell
        open
        onOpenChange={(open) => !open && onClose({ estimate: false })}
        title="Reference points"
        width="95vw"
        height="92vh"
        image={image}
        details={details}
        actions={actions}
      />
      <ModelSetupDialog
        request={setup}
        modelName="Depth model for distance estimation"
        modelEmoji="📏"
        onClose={(ready) => {
          setSetup(null);
          if (ready && input) check.mutate(input);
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


/**
 * Interactive annotation canvas using react-konva.
 *
 * Draws every visible box (`frameBoxes`) and supports drawing,
 * moving and resizing them, on a photo and on a clip's frame alike.
 * There is no delete: a wrong box is marked false through its label
 * pill, like any other box. Keys belong to the host component; this
 * only reacts to props.
 *
 * While the picture asked for is on its way the old one stays, dimmed
 * and blurred, without its boxes and without pointer events, and the
 * host hears `onLoadingChange(true)`: nothing is drawn, dragged or
 * judged on a picture that is not the one asked for. A frame of a clip
 * can take seconds on a slow drive, and a box drawn on the old pixels
 * would be saved with the new frame's number.
 */

import { t } from "i18next";
import { toast } from "sonner";
import React, { useCallback, useEffect, useRef, useState } from "react";
import { Stage, Layer, Rect, Text, Image as KonvaImage, Transformer, Shape, Group } from "react-konva";
import type Konva from "konva";
import { useMutation } from "@tanstack/react-query";
import { ImageOff } from "lucide-react";
import { Button } from "../ui/button";
import { FrameWait } from "./FrameWait";
import { detectionsApi } from "../../api/detections";
import { reportMissingMedia } from "../../hooks/useBrokenDeployments";
import { getDetectionColor } from "../../lib/detection-utils";
import { canvasImage, frameImageUrl } from "../../lib/clip-frames";
import { frameBoxes, hiddenFrameBoxes } from "../../lib/track-utils";

/** Konva name of a box drawn by "show all stored boxes". */
const STORED_BOX = "stored-box";
import { basename } from "../../lib/path-utils";
import {
  roundedRectPath,
  computePillLayout,
  placePill,
  lineY,
  FONT,
  OVERLAY_FONT_FAMILY,
  TEXT_START_X,
  BBOX_CORNER_RADIUS,
  BBOX_OPACITY,
  DIM_FILL,
  OTHER_BOX_DIM,
  PILL_BG,
} from "../../lib/detection-overlay";
import type { FileWithDetections, DetectionResponse } from "../../api/types";
import { useSpeciesColorsVersion } from "../../utils/species-colors";

/** Minimum gap between Shift+wheel frame steps: a steady eight frames a
 *  second however fast the wheel or trackpad fires. */
const SCRUB_THROTTLE_MS = 120;

interface AnnotationCanvasProps {
  file: FileWithDetections;
  detectionThreshold: number;
  selectedDetectionId: string | null;
  onSelectDetection: (id: string | null) => void;
  /** Fired when the user clicks a box's label pill — opens the relabel
   *  dialog for that detection. The selected box is highlighted so it's
   *  clear which one is being edited. */
  onRequestRelabel?: (id: string) => void;
  drawMode: boolean;
  onDrawModeChange: (active: boolean) => void;
  /**
   * Called after a successful create / update / delete mutation. The parent
   * is responsible for invalidating its own query keys (sequences vs files vs
   * grid lists). The canvas itself does not know which keys to touch.
   */
  onMutated?: () => void;
  /** Fired with the new detection's id right after a box is drawn, on
   *  top of `onMutated`. Separate because the owner may want to follow
   *  a fresh box up (asking which species it is), which is not true of
   *  a move, a resize or a delete. */
  onCreated?: (detectionId: string) => void;
  /** `true` when a picture is asked for, `false` once it is on screen
   *  (not on a failed one: a picture that is not there stays "not
   *  ready"). The Files viewer holds its verdicts on `true`, the frame
   *  gate, and on `false` warms the frame the next verdict will land
   *  on, at that moment and not before, so two decodes never compete
   *  for the same slow drive. */
  onLoadingChange?: (loading: boolean) => void;
  /** Shift+wheel steps to the previous/next frame instead of zooming.
   *  `delta` is the wheel deltaY (negative = up/previous). */
  onScrubFrame?: (delta: number) => void;
  /** Videos: show this frame's still instead of the best frame (a
   *  track's representative frame, see `stillFrameFor`). Boxes drawn
   *  and shown follow the frame on screen. */
  frameNumber?: number;
  /** View-only: boxes render but are not interactive (no drag / select /
   *  relabel), so a drag anywhere pans the zoomed image. Used by the Counts
   *  modal, where label/box editing lives on the Labels page. */
  readOnly?: boolean;
  imageFilter?: string;
  defaultCategory?: string;
  defaultLabel?: string;
  boxesHidden?: boolean;
  /** Also draw every stored box the frame does not show (below the
   *  threshold, marked false, on a track not on show), dashed and not
   *  clickable. True only while "show all stored boxes" is held. */
  showAllBoxes: boolean;
  exportFnRef?: React.MutableRefObject<(() => void) | null>;
  zoomFnRef?: React.MutableRefObject<{
    zoomIn: () => void;
    zoomOut: () => void;
    resetZoom: () => void;
    getZoom: () => number;
  } | null>;
  /** A click on the picture, as fractions of it, origin top left. A
   *  press that moves more than a few pixels is a pan, not a click. Used
   *  by the distance reference dialog to place points. */
  onImageClick?: (x: number, y: number) => void;
  /** Keep the zoom and the pan when the file changes. For pictures of one
   *  camera at one position, where a spot sits at the same place in every
   *  picture: the distance reference dialog. */
  keepZoom?: boolean;
  /** Konva nodes drawn above the picture and the boxes, in stage
   *  coordinates (the picture is `width` by `height`), so they follow
   *  zoom and pan. `zoom` lets a line keep its width on screen. They do
   *  not take the pointer. */
  overlay?: (stage: { width: number; height: number; zoom: number }) => React.ReactNode;
}

/** How far a press may move, in screen pixels, and still be a click. */
const CLICK_SLOP_PX = 4;

interface DrawingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export function AnnotationCanvas({
  file,
  detectionThreshold,
  selectedDetectionId,
  onSelectDetection,
  onRequestRelabel,
  drawMode,
  onDrawModeChange,
  onMutated,
  onCreated,
  onLoadingChange,
  onScrubFrame,
  frameNumber,
  readOnly,
  imageFilter,
  defaultCategory,
  defaultLabel,
  boxesHidden,
  showAllBoxes,
  exportFnRef,
  zoomFnRef,
  onImageClick,
  overlay,
  keepZoom,
}: AnnotationCanvasProps) {
  // Repaint when the project's colour map lands or changes.
  useSpeciesColorsVersion();
  const stageRef = useRef<Konva.Stage>(null);
  const transformerRef = useRef<Konva.Transformer>(null);
  // The last Shift+wheel step: a trackpad fires a burst of wheel events
  // per swipe, so without a gap one flick would jump dozens of frames,
  // each a decode from the clip. Held here, where the input arrives,
  // rather than by each owner (the Counts modal used to).
  const lastScrubRef = useRef(0);
  const containerRef = useRef<HTMLDivElement>(null);
  const [image, setImage] = useState<HTMLImageElement | null>(null);
  const [loading, setLoading] = useState(true);
  // Bumped by "Try again" on a failed picture: the same URL is asked
  // for once more. The browser does not cache the error, so it is a
  // real request; the URL stays, so a success is cached as usual.
  const [attempt, setAttempt] = useState(0);
  // The picture is gone from disk (a moved / disconnected deployment
  // folder). Without this the stage stayed black and the boxes drew on
  // top of nothing, so the file read as an all-black photo the AI had
  // somehow found animals in.
  const [imageFailed, setImageFailed] = useState(false);
  // Read through a ref by the load effect, so a new callback identity
  // does not restart the load of the picture on screen.
  const onLoadingChangeRef = useRef(onLoadingChange);
  useEffect(() => {
    onLoadingChangeRef.current = onLoadingChange;
  }, [onLoadingChange]);
  const [stageSize, setStageSize] = useState({ width: 800, height: 600 });
  // The box being drawn, for the preview only. Where the drag started
  // lives in a ref: pointer events can come faster than React renders,
  // and a move or a release read from the last render's state was lost
  // (a quick flick saved a box short of the release, or nothing).
  const [drawingBox, setDrawingBox] = useState<DrawingBox | null>(null);
  const drawStartRef = useRef<{ x: number; y: number } | null>(null);
  const [zoom, setZoom] = useState(1);
  const [stagePos, setStagePos] = useState({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);
  const lastPanPosRef = useRef({ x: 0, y: 0 });

  const imageUrl = frameImageUrl(file.id, frameNumber);
  const imgWidth = file.width_px || 1;
  const imgHeight = file.height_px || 1;

  // The boxes of the frame the canvas is rendering, by the one rule
  // every rendered still and the player share (`frameBoxes`).
  const filteredDetections = frameBoxes(file, detectionThreshold, frameNumber);
  // Lowest score first, so where they overlap the likelier box is drawn
  // last, on top, and its pill is the one you can read.
  const storedOnlyBoxes = showAllBoxes
    ? hiddenFrameBoxes(file, detectionThreshold, frameNumber).sort(
        (a, b) => a.confidence - b.confidence,
      )
    : [];
  // Every box on an editable still can be moved and resized, a clip's
  // frame like a photo (2026-11-03; a clip's boxes were fixed before).
  // The Counts modal mounts the canvas read-only, so only the Files
  // viewer edits. Moving a track's card drops the track's stored crop
  // on the backend, so the card is re-cut at the new box.
  const editable = !readOnly;

  // Update stage size based on container. Defined before the image-load
  // effect below because that effect lists it as a dependency (a const from
  // useCallback is in the temporal dead zone until its own line runs).
  const updateStageSize = useCallback(
    (naturalWidth: number, naturalHeight: number) => {
      if (!containerRef.current) return;
      const containerWidth = containerRef.current.clientWidth;
      const containerHeight = containerRef.current.clientHeight;

      const scaleX = containerWidth / naturalWidth;
      const scaleY = containerHeight / naturalHeight;
      // Fit, also upward: a small photo (848 px) kept its own size and
      // left the stage, and so the zoom, a small box in a large viewer.
      const scale = Math.min(scaleX, scaleY);

      setStageSize({
        width: naturalWidth * scale,
        height: naturalHeight * scale,
      });
    },
    []
  );

  // Load image. Keep the previous image on screen while the next one loads
  // (so rapid navigation / auto-play doesn't flash black between frames), and
  // hide the boxes while `loading` so the old image is never shown with the
  // new file's detections. Stale loads (A → B → C where B's onload fires after
  // C has started) are ignored via `cancelled`.
  useEffect(() => {
    let cancelled = false;
    // Clear the previous file's verdict up front, so stepping from a
    // missing file to a present one does not keep the placeholder.
    setImageFailed(false);
    const img = canvasImage();
    const settle = () => {
      if (cancelled) return;
      setImage(img);
      updateStageSize(img.naturalWidth, img.naturalHeight);
      setImageFailed(false);
      setLoading(false);
      onLoadingChangeRef.current?.(false);
    };
    img.onload = settle;
    img.onerror = () => {
      if (cancelled) return;
      setLoading(false);
      setImageFailed(true);
      reportMissingMedia(file.deployment_id);
    };
    img.src = imageUrl;
    // Auto-play prefetches the next frame, so by the time we get here the
    // image is often already cached and decoded. A cached image is `complete`
    // as soon as `src` is set, and in that case `onload` may never fire —
    // which would leave `loading` stuck true and the boxes never rendered
    // (the intermittent "no boxes at all" during a loop). Resolve it
    // synchronously instead: image + boxes swap together, with no hidden-box
    // gap. Only mark `loading` when the bitmap genuinely isn't ready yet.
    if (img.complete && img.naturalWidth > 0) {
      settle();
    } else {
      setLoading(true);
      onLoadingChangeRef.current?.(true);
    }
    return () => {
      cancelled = true;
    };
  }, [imageUrl, updateStageSize, file.deployment_id, attempt]);

  // Resize observer
  useEffect(() => {
    if (!containerRef.current || !image) return;
    const observer = new ResizeObserver(() => {
      updateStageSize(image.naturalWidth, image.naturalHeight);
    });
    observer.observe(containerRef.current);
    return () => observer.disconnect();
  }, [image, updateStageSize]);

  // Reset zoom when file changes
  useEffect(() => {
    if (keepZoom) return;
    setZoom(1);
    setStagePos({ x: 0, y: 0 });
  }, [file.id, keepZoom]);

  // Update transformer when selection changes
  useEffect(() => {
    if (!transformerRef.current || !stageRef.current) return;

    const stage = stageRef.current;
    if (selectedDetectionId) {
      // eslint-disable-next-line i18next/no-literal-string -- a Konva selector
      const node = stage.findOne(`#det-${selectedDetectionId}`);
      if (node) {
        transformerRef.current.nodes([node]);
        transformerRef.current.getLayer()?.batchDraw();
        return;
      }
    }
    transformerRef.current.nodes([]);
    transformerRef.current.getLayer()?.batchDraw();
  }, [selectedDetectionId, filteredDetections]);

  // Pulse selected detection bbox on selection change
  useEffect(() => {
    if (!selectedDetectionId || !stageRef.current) return;
    // eslint-disable-next-line i18next/no-literal-string -- a Konva selector
    const node = stageRef.current.findOne(`#det-${selectedDetectionId}`);
    if (!node) return;
    node.to({ opacity: 1, duration: 0.15, onFinish: () => {
      node.to({ opacity: 0.5, duration: 0.25 });
    }});
  }, [selectedDetectionId]);

  // Register export function for download button
  useEffect(() => {
    if (!exportFnRef) return;
    exportFnRef.current = () => {
      const stage = stageRef.current;
      if (!stage) return;
      // Save current transform and reset for clean export
      const savedScale = { x: stage.scaleX(), y: stage.scaleY() };
      const savedPos = { x: stage.x(), y: stage.y() };
      stage.scale({ x: 1, y: 1 });
      stage.position({ x: 0, y: 0 });

      const transformer = transformerRef.current;
      const wasVisible = transformer?.visible();
      transformer?.visible(false);
      // The annotated download always carries the labels and the spotlight
      // dim. Labels are already on screen everywhere now; the spotlight is
      // still hidden on screen in read-only (Counts) mode, so force it on
      // just for the export and restore it after.
      const pills = stage.find(".label-pill");
      const spots = stage.find(".spotlight");
      // Boxes shown by holding I are not results: never in the download.
      const stored = stage.find(`.${STORED_BOX}`);
      [...pills, ...spots].forEach((n) => n.visible(true));
      stored.forEach((n) => n.visible(false));
      stage.batchDraw();

      const pixelRatio = Math.max(1, imgWidth / stage.width());
      const dataUrl = stage.toDataURL({ pixelRatio });

      // Restore transform, transformer, and on-screen annotation visibility:
      // pills stay shown, the spotlight reverts to its read-only state.
      transformer?.visible(wasVisible ?? true);
      pills.forEach((n) => n.visible(true));
      spots.forEach((n) => n.visible(!readOnly));
      stored.forEach((n) => n.visible(true));
      stage.scale(savedScale);
      stage.position(savedPos);
      stage.batchDraw();

      // Trigger download
      const fileName =
        basename(file.file_path).replace(/\.[^.]+$/, "") || "image";
      const link = document.createElement("a");
      // eslint-disable-next-line i18next/no-literal-string -- a file name
      link.download = `${fileName}_annotated.png`;
      link.href = dataUrl;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    };
  }, [exportFnRef, image, file.file_path, imgWidth, readOnly]);

  // Register zoom functions for external buttons
  useEffect(() => {
    if (!zoomFnRef) return;
    const zoomBy = (direction: 1 | -1) => {
      const factor = 1.3;
      const oldScale = zoom;
      const newScale = Math.min(
        5,
        Math.max(1, oldScale * (direction > 0 ? factor : 1 / factor))
      );
      if (newScale === 1) {
        setZoom(1);
        setStagePos({ x: 0, y: 0 });
        return;
      }
      // Zoom toward center of stage
      const cx = stageSize.width / 2;
      const cy = stageSize.height / 2;
      const mousePointTo = {
        x: (cx - stagePos.x) / oldScale,
        y: (cy - stagePos.y) / oldScale,
      };
      const newPos = clampPos(
        { x: cx - mousePointTo.x * newScale, y: cy - mousePointTo.y * newScale },
        newScale
      );
      setZoom(newScale);
      setStagePos(newPos);
    };
    zoomFnRef.current = {
      zoomIn: () => zoomBy(1),
      zoomOut: () => zoomBy(-1),
      resetZoom: () => { setZoom(1); setStagePos({ x: 0, y: 0 }); },
      getZoom: () => zoom,
    };
  });

  // Simpler conversion: just scale normalized -> stage pixels
  const normToPixel = (v: number, dim: number) =>
    v * (dim === imgWidth ? stageSize.width : stageSize.height);
  const pixelToNorm = (v: number, dim: number) =>
    v / (dim === imgWidth ? stageSize.width : stageSize.height);

  // Create detection mutation. The drawn box is anchored to whatever
  // pixels the canvas is rendering: for a clip the frame shown
  // (`frameNumber`, the cover when undefined), stamped on the new row,
  // where the backend makes it a one-frame track. Without the stamp
  // `frameBoxes` would filter the fresh box out of the overlay and the
  // box would vanish as soon as the mouse is released.
  const createMutation = useMutation({
    mutationFn: (box: DrawingBox) => {
      const normX = pixelToNorm(box.x, imgWidth);
      const normY = pixelToNorm(box.y, imgHeight);
      const normW = pixelToNorm(box.width, imgWidth);
      const normH = pixelToNorm(box.height, imgHeight);
      return detectionsApi.create({
        file_id: file.id,
        category: defaultCategory,
        bbox_x: Math.max(0, Math.min(1, normX)),
        bbox_y: Math.max(0, Math.min(1, normY)),
        bbox_width: Math.max(0, Math.min(1, normW)),
        bbox_height: Math.max(0, Math.min(1, normH)),
        label: defaultLabel,
        frame_number:
          file.file_type === "video"
            ? frameNumber ?? file.best_frame_number ?? null
            : null,
      });
    },
    onSuccess: (created) => {
      onMutated?.();
      onCreated?.(created.id);
    },
    // A box that could not be saved vanishes from the canvas, so say why
    // (a video frame missing, a detector the catalog gives no class to).
    onError: (err: Error) => toast.error(t("viewer.box.saveFailed", "Could not save the box"), { description: err.message }),
  });

  // Update detection mutation (for move/resize)
  const updateMutation = useMutation({
    mutationFn: ({
      id,
      x,
      y,
      width,
      height,
    }: {
      id: string;
      x: number;
      y: number;
      width: number;
      height: number;
    }) => {
      return detectionsApi.update(id, {
        bbox_x: Math.max(0, Math.min(1, pixelToNorm(x, imgWidth))),
        bbox_y: Math.max(0, Math.min(1, pixelToNorm(y, imgHeight))),
        bbox_width: Math.max(0, Math.min(1, pixelToNorm(width, imgWidth))),
        bbox_height: Math.max(0, Math.min(1, pixelToNorm(height, imgHeight))),
      });
    },
    onSuccess: () => onMutated?.(),
  });

  // Convert screen pointer position to stage coordinates (accounting for zoom/pan)
  const getStagePointerPos = () => {
    const pointer = stageRef.current?.getPointerPosition();
    if (!pointer) return null;
    return {
      x: (pointer.x - stagePos.x) / zoom,
      y: (pointer.y - stagePos.y) / zoom,
    };
  };

  // Clamp pan position so image stays visible
  const clampPos = (pos: { x: number; y: number }, z: number) => ({
    x: Math.min(0, Math.max(pos.x, stageSize.width * (1 - z))),
    y: Math.min(0, Math.max(pos.y, stageSize.height * (1 - z))),
  });

  // Plain wheel = zoom; Shift+wheel = step to the prev/next frame.
  const handleWheel = (e: Konva.KonvaEventObject<WheelEvent>) => {
    e.evt.preventDefault();
    if (e.evt.shiftKey && onScrubFrame) {
      const now = performance.now();
      if (now - lastScrubRef.current < SCRUB_THROTTLE_MS) return;
      lastScrubRef.current = now;
      // Holding Shift makes the browser remap the wheel to the horizontal
      // axis (deltaY becomes 0, the value lands in deltaX), so scrub on
      // whichever axis actually carries the scroll.
      const d =
        Math.abs(e.evt.deltaY) >= Math.abs(e.evt.deltaX)
          ? e.evt.deltaY
          : e.evt.deltaX;
      onScrubFrame(d);
      return;
    }
    const stage = stageRef.current;
    const pointer = stage?.getPointerPosition();
    if (!pointer) return;

    const oldScale = zoom;
    const mousePointTo = {
      x: (pointer.x - stagePos.x) / oldScale,
      y: (pointer.y - stagePos.y) / oldScale,
    };

    const direction = e.evt.deltaY > 0 ? -1 : 1;
    const factor = 1.1;
    const newScale = Math.min(
      5,
      Math.max(1, oldScale * (direction > 0 ? factor : 1 / factor))
    );

    if (newScale === 1) {
      setZoom(1);
      setStagePos({ x: 0, y: 0 });
      return;
    }

    const newPos = clampPos(
      {
        x: pointer.x - mousePointTo.x * newScale,
        y: pointer.y - mousePointTo.y * newScale,
      },
      newScale
    );
    setZoom(newScale);
    setStagePos(newPos);
  };

  // Where a press that may be a click began, in screen pixels.
  const clickStartRef = useRef<{ x: number; y: number } | null>(null);

  // Mouse handlers for drawing and panning
  const handleMouseDown = (e: Konva.KonvaEventObject<PointerEvent>) => {
    const target = e.target;
    const isEmptyArea =
      target === stageRef.current || target.className === "Image";
    clickStartRef.current =
      onImageClick && !drawMode && isEmptyArea
        ? { x: e.evt.clientX, y: e.evt.clientY }
        : null;

    if (drawMode) {
      const pos = getStagePointerPos();
      if (!pos) return;
      drawStartRef.current = pos;
      setDrawingBox({ x: pos.x, y: pos.y, width: 0, height: 0 });
      // Keep this pointer's moves and release coming while it is outside
      // the canvas, so a box can be dragged to the picture's edge from
      // anywhere; the browser ends the capture when the button goes up.
      // A bonus, not a must: the browser throws when the pointer is no
      // longer active, and the box is then drawn inside the canvas only.
      try {
        stageRef.current?.content?.setPointerCapture(e.evt.pointerId);
      } catch {
        // Not captured; drawing goes on without it.
      }
      return;
    }

    if (isEmptyArea) {
      onSelectDetection(null);
      if (zoom > 1) {
        setIsPanning(true);
        const pointer = stageRef.current?.getPointerPosition();
        if (pointer) lastPanPosRef.current = { x: pointer.x, y: pointer.y };
      }
    }
  };

  const handleMouseMove = () => {
    if (isPanning) {
      const pointer = stageRef.current?.getPointerPosition();
      if (!pointer) return;
      const dx = pointer.x - lastPanPosRef.current.x;
      const dy = pointer.y - lastPanPosRef.current.y;
      lastPanPosRef.current = { x: pointer.x, y: pointer.y };
      setStagePos((prev) => clampPos({ x: prev.x + dx, y: prev.y + dy }, zoom));
      return;
    }

    const start = drawStartRef.current;
    if (!start) return;
    const pos = getStagePointerPos();
    if (!pos) return;
    setDrawingBox({ x: start.x, y: start.y, width: pos.x - start.x, height: pos.y - start.y });
  };

  const handleMouseUp = (e: Konva.KonvaEventObject<PointerEvent>) => {
    const clickStart = clickStartRef.current;
    clickStartRef.current = null;
    if (
      clickStart &&
      onImageClick &&
      Math.hypot(e.evt.clientX - clickStart.x, e.evt.clientY - clickStart.y) <= CLICK_SLOP_PX
    ) {
      const pos = getStagePointerPos();
      if (pos) {
        const fraction = (v: number, max: number) => Math.min(1, Math.max(0, v / max));
        onImageClick(fraction(pos.x, stageSize.width), fraction(pos.y, stageSize.height));
      }
    }
    if (isPanning) {
      setIsPanning(false);
      return;
    }

    const start = drawStartRef.current;
    if (!start) return;
    drawStartRef.current = null;
    setDrawingBox(null);
    // Drawing was switched off mid-drag (Escape): the box is dropped,
    // not saved.
    if (!drawMode) return;

    // The end corner is where the pointer is let go, not the last move
    // the preview drew. Both corners, either way round, held to the
    // picture: a drag that ran past the edge ends the box at the edge.
    // Clamped as corners, so a box is never wider than the picture
    // leaves it.
    const end = getStagePointerPos() ?? start;
    const edge = (v: number, max: number) => Math.min(max, Math.max(0, v));
    const x0 = edge(Math.min(start.x, end.x), stageSize.width);
    const x1 = edge(Math.max(start.x, end.x), stageSize.width);
    const y0 = edge(Math.min(start.y, end.y), stageSize.height);
    const y1 = edge(Math.max(start.y, end.y), stageSize.height);
    const box = { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };

    // Minimum size check (at least 10px in stage coords)
    if (box.width > 10 && box.height > 10) {
      createMutation.mutate(box);
      // One-shot: a committed box returns the canvas to normal so the
      // common "add one box" case costs no extra exit click. Consistent
      // with the other one-shot create-actions (Add observation). Draw
      // several by re-pressing D / the toolbar button. A stray sub-minimum
      // click below is NOT a commit, so it leaves draw mode armed.
      onDrawModeChange(false);
    }
  };

  // Handle drag end for moving boxes
  const handleDragEnd = (
    detection: DetectionResponse,
    e: Konva.KonvaEventObject<DragEvent>,
  ) => {
    const node = e.target;
    updateMutation.mutate({
      id: detection.id,
      x: node.x(),
      y: node.y(),
      width: node.width() * node.scaleX(),
      height: node.height() * node.scaleY(),
    });
  };

  // Handle transform end for resizing
  const handleTransformEnd = (
    detection: DetectionResponse,
    e: Konva.KonvaEventObject<Event>,
  ) => {
    const node = e.target;
    const newWidth = node.width() * node.scaleX();
    const newHeight = node.height() * node.scaleY();
    node.scaleX(1);
    node.scaleY(1);

    updateMutation.mutate({
      id: detection.id,
      x: node.x(),
      y: node.y(),
      width: newWidth,
      height: newHeight,
    });
  };

  // Nothing to annotate when the picture is gone, so the whole stage is
  // replaced rather than left black with boxes floating on it. The banner
  // on Labels / Counts carries the "why" and the way to fix it; this only
  // has to stop the file reading as a corrupted photo.
  if (imageFailed) {
    return (
      <div
        ref={containerRef}
        className="relative w-full h-full flex flex-col items-center justify-center gap-3 bg-neutral-200 dark:bg-neutral-800"
      >
        <ImageOff className="h-10 w-10 text-neutral-400 dark:text-neutral-500" />
        {/* A frame cut from a clip fails for more reasons than a stored
            picture (the drive too slow to decode it in time, see
            `DECODE_TIMEOUT_S`), and the canvas cannot tell them apart,
            so it names none. A second click on the same bar changes
            nothing and so asks for nothing: the button is the retry. */}
        <p className="text-sm text-neutral-500 dark:text-neutral-400">
          {file.file_type === "video" && frameNumber != null
            ? t("viewer.image.frameUnreadable", "This frame could not be read from the clip.")
            : t("viewer.image.missing", "This picture can't be found on disk")}
        </p>
        <Button variant="outline" size="sm" onClick={() => setAttempt((n) => n + 1)}>
          {t("common.tryAgain", "Try again")}
        </Button>
      </div>
    );
  }

  return (
    <div
      ref={containerRef}
      className="relative w-full h-full flex items-center justify-center"
      style={{
        cursor: drawMode
          ? "crosshair"
          : isPanning
            ? "grabbing"
            : zoom > 1
              ? "grab"
              : "default",
        filter: imageFilter,
      }}
    >
      {/* A frame of a clip on its way: say so at once, and why past a
          few seconds. Keyed by the frame, so each wait starts at zero. */}
      {loading && file.file_type === "video" && <FrameWait key={imageUrl} />}
      {/* Holding I with nothing extra stored: say so, or the hold looks
          broken. FrameWait's chip, so the two read as one family. */}
      {showAllBoxes && !loading && storedOnlyBoxes.length === 0 && (
        <div className="pointer-events-none absolute left-2 top-2 z-10 rounded bg-black/60 px-2 py-1 text-xs text-white">
          {t("viewer.boxes.noneStored", "No other boxes on this frame")}
        </div>
      )}
      {/* The frame gate's look (header): while the picture asked for
          is on its way, the old one is dimmed and blurred and takes no
          pointer. The chip above stays crisp. */}
      <div className={loading ? "pointer-events-none blur-sm opacity-50" : undefined}>
      <Stage
        ref={stageRef}
        width={stageSize.width}
        height={stageSize.height}
        scaleX={zoom}
        scaleY={zoom}
        x={stagePos.x}
        y={stagePos.y}
        onWheel={handleWheel}
        // Pointer events, not mouse events: Konva feeds its mouse events
        // from the DOM's mouse events, which carry no pointer id, so a
        // draw could not capture the pointer and stopped at the canvas
        // edge. The same handlers, for mouse, pen and touch alike.
        onPointerDown={handleMouseDown}
        onPointerMove={handleMouseMove}
        onPointerUp={handleMouseUp}
      >
        {/* Background image layer */}
        <Layer>
          {image && (
            <KonvaImage
              image={image}
              width={stageSize.width}
              height={stageSize.height}
            />
          )}
        </Layer>

        {/* Detections layer */}
        <Layer>
          {/* Spotlight dim overlay — darkens everything outside bounding
              boxes. Hidden on screen in read-only (Counts) mode so the focus
              is a clean study view, but still drawn into the download. */}
          {!loading && !boxesHidden && filteredDetections.length > 0 && (
            <Shape
              name="spotlight"
              visible={!readOnly}
              sceneFunc={(context) => {
                const ctx = context._context;
                ctx.save();
                // Dark overlay over entire stage
                ctx.fillStyle = DIM_FILL;
                ctx.fillRect(0, 0, stageSize.width, stageSize.height);
                // Erase box regions — overlapping boxes merge cleanly
                ctx.globalCompositeOperation = "destination-out";
                ctx.fillStyle = "black";
                for (const det of filteredDetections) {
                  ctx.beginPath();
                  roundedRectPath(
                    ctx,
                    normToPixel(det.bbox_x, imgWidth),
                    normToPixel(det.bbox_y, imgHeight),
                    normToPixel(det.bbox_width, imgWidth),
                    normToPixel(det.bbox_height, imgHeight),
                    BBOX_CORNER_RADIUS,
                  );
                  ctx.fill();
                }
                ctx.restore();
              }}
              listening={false}
            />
          )}

          {/* "Show all stored boxes": dashed and never clickable. Drawn
              under the real boxes: a weak box is often a near copy of a
              strong one, and its pill must not cover the result's. Named
              STORED_BOX so the annotated download hides them. */}
          {!loading &&
            storedOnlyBoxes.map((detection) => {
              const box = {
                x: normToPixel(detection.bbox_x, imgWidth),
                y: normToPixel(detection.bbox_y, imgHeight),
                width: normToPixel(detection.bbox_width, imgWidth),
                height: normToPixel(detection.bbox_height, imgHeight),
              };
              const pill = computePillLayout(detection);
              const at = placePill(
                box,
                { width: pill.pillWidth, height: pill.pillHeight },
                stageSize,
              );
              return (
                <Group key={detection.id} name={STORED_BOX} listening={false}>
                  <Rect
                    {...box}
                    stroke={pill.color}
                    strokeWidth={2 / zoom}
                    dash={[6 / zoom, 4 / zoom]}
                    cornerRadius={BBOX_CORNER_RADIUS}
                  />
                  <Group x={at.x} y={at.y}>
                    <Rect
                      width={pill.pillWidth}
                      height={pill.pillHeight}
                      fill={PILL_BG}
                      cornerRadius={BBOX_CORNER_RADIUS}
                    />
                    {pill.lines.map((text, line) => (
                      <Text
                        key={line}
                        x={TEXT_START_X}
                        y={lineY(line)}
                        text={text}
                        fill="white"
                        fontSize={FONT}
                        fontFamily={OVERLAY_FONT_FAMILY}
                      />
                    ))}
                  </Group>
                </Group>
              );
            })}

          {!loading && !boxesHidden && filteredDetections.map((detection) => {
            const x = normToPixel(detection.bbox_x, imgWidth);
            const y = normToPixel(detection.bbox_y, imgHeight);
            const w = normToPixel(detection.bbox_width, imgWidth);
            const h = normToPixel(detection.bbox_height, imgHeight);
            const color = getDetectionColor(detection);
            const isSelected = selectedDetectionId === detection.id;
            // The shared selection rule: the others fade, pill included.
            const dim = selectedDetectionId && !isSelected ? OTHER_BOX_DIM : 1;
            const pill = computePillLayout(detection);
            // Read-only focus uses a slightly bolder colored line so it
            // stays dominant.
            const colorW = readOnly
              ? isSelected
                ? 2.9
                : 2.25
              : isSelected
                ? 3
                : 2;
            // In read-only mode keep the line a constant screen width by
            // dividing out the zoom, so zooming into a small animal gives a
            // thin border (not one scaled up to eat the pixels).
            const zDiv = readOnly ? zoom : 1;
            const lineW = colorW / zDiv;

            const { x: pillX, y: pillY } = placePill(
              { x, y, width: w, height: h },
              { width: pill.pillWidth, height: pill.pillHeight },
              stageSize,
            );

            return (
              <React.Fragment key={detection.id}>
                {/* Bounding box (stroke only, rounded) */}
                <Rect
                  id={`det-${detection.id}`}
                  x={x}
                  y={y}
                  width={w}
                  height={h}
                  stroke={color}
                  strokeWidth={lineW}
                  opacity={(readOnly ? 1 : BBOX_OPACITY) * dim}
                  fill="transparent"
                  cornerRadius={BBOX_CORNER_RADIUS}
                  listening={!readOnly}
                  draggable={!drawMode && editable}
                  onClick={() => onSelectDetection(detection.id)}
                  onTap={() => onSelectDetection(detection.id)}
                  onDragEnd={(e) => handleDragEnd(detection, e)}
                  onTransformEnd={(e) => handleTransformEnd(detection, e)}
                />
                {/* Label pill — click to relabel this box in place. Shown in
                    read-only (Counts) mode too: when skimming or looping an
                    event you can't cross-reference box colours against a
                    legend at speed, so the per-box species is what makes the
                    scene readable. The show/hide AI overlays toggle (B) clears
                    them along with the boxes when a frame gets too busy. */}
                <Group
                  name="label-pill"
                  visible={true}
                  opacity={dim}
                  x={pillX}
                  y={pillY}
                  listening={!drawMode}
                  onClick={() => {
                    onSelectDetection(detection.id);
                    onRequestRelabel?.(detection.id);
                  }}
                  onTap={() => {
                    onSelectDetection(detection.id);
                    onRequestRelabel?.(detection.id);
                  }}
                  onMouseEnter={(e) => {
                    const c = e.target.getStage()?.container();
                    if (c) c.style.cursor = "pointer";
                  }}
                  onMouseLeave={(e) => {
                    // Cleared, not set: the container's own rule (crosshair
                    // while drawing, grab when zoomed) then applies again.
                    // Writing "default" here stuck, and drawing showed an
                    // arrow after any label had been hovered (2026-11-05).
                    const c = e.target.getStage()?.container();
                    if (c) c.style.cursor = "";
                  }}
                >
                  <Rect
                    width={pill.pillWidth}
                    height={pill.pillHeight}
                    fill={PILL_BG}
                    cornerRadius={BBOX_CORNER_RADIUS}
                  />
                  {pill.lines.map((text, line) => (
                    <Text
                      key={line}
                      x={TEXT_START_X}
                      y={lineY(line)}
                      text={text}
                      fill="white"
                      fontSize={FONT}
                      fontFamily={OVERLAY_FONT_FAMILY}
                    />
                  ))}
                </Group>
              </React.Fragment>
            );
          })}

          {/* Drawing box preview */}
          {drawMode && drawingBox && (
            <Rect
              x={drawingBox.x}
              y={drawingBox.y}
              width={drawingBox.width}
              height={drawingBox.height}
              stroke="#0f6064"
              strokeWidth={2}
              dash={[5, 5]}
              listening={false}
            />
          )}

          {/* Transformer for selected box */}
          <Transformer
            ref={transformerRef}
            visible={!boxesHidden && editable}
            rotateEnabled={false}
            keepRatio={false}
            enabledAnchors={[
              "top-left",
              "top-right",
              "bottom-left",
              "bottom-right",
              "middle-left",
              "middle-right",
              "top-center",
              "bottom-center",
            ]}
            borderStroke="#0f6064"
            anchorFill="#0f6064"
            anchorSize={8}
          />
        </Layer>

        {overlay && (
          <Layer listening={false}>
            {overlay({ width: stageSize.width, height: stageSize.height, zoom })}
          </Layer>
        )}
      </Stage>
      </div>
    </div>
  );
}

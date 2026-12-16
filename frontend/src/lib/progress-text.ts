/**
 * The progress lines of the backend, in the language of the app.
 *
 * A worker sends its line in English, plus a code and the values in it
 * (`ProgressText` in backend/app/core/progress_text.py). The code decides the
 * text here. A line without a code is a raw line of a tool, such as the
 * package that is being installed, and is shown as it is.
 *
 * `tests/test_progress_text.py` in the backend fails when a code or its
 * English differs between the two sides.
 */

import { t } from "i18next";

import { formatNumber } from "./numbers";

/** `values` can hold a line inside a line: "Step 1/2 - Downloading...". */
export interface ProgressStep {
  code: string;
  values: Record<string, string | number | ProgressStep>;
}

type Values = Record<string, string>;

const TEXTS: Record<string, (values: Values) => string> = {
  "bundle.cancelled": () => t("progress.bundle.cancelled", "Export cancelled"),
  "bundle.check": () => t("progress.bundle.check", "Checking the bundle"),
  "bundle.connect": () => t("progress.bundle.connect", "Connecting folders"),
  "bundle.create": () => t("progress.bundle.create", "Creating project, sites and labels"),
  "bundle.folders": () => t("progress.bundle.folders", "Checking folders"),
  "bundle.imported": () => t("progress.bundle.imported", "Bundle imported"),
  "bundle.media": () => t("progress.bundle.media", "Copying photos and videos"),
  "bundle.prepare": () => t("progress.bundle.prepare", "Preparing bundle"),
  "bundle.replace": () => t("progress.bundle.replace", "Removing replaced deployments"),
  "bundle.table": (values) => t("progress.bundle.table", "Copying {{table}}", values),
  "bundle.written": () => t("progress.bundle.written", "Bundle written"),
  "camtrap.done": () => t("progress.camtrap.done", "Export written"),
  "camtrap.tables": () => t("progress.camtrap.tables", "Building tables..."),
  "camtrap.thumbnails": (values) => t("progress.camtrap.thumbnails", "Generating thumbnails ({{done}}/{{total}})", values),
  "camtrap.zip": () => t("progress.camtrap.zip", "Packaging ZIP..."),
  "classify.load": () => t("progress.classify.load", "Loading classification model..."),
  "classify.run": () => t("progress.classify.run", "Classifying..."),
  "detect.done": () => t("progress.detect.done", "Detection complete"),
  "detect.load": () => t("progress.detect.load", "Initializing detector..."),
  "detect.prepare": () => t("progress.detect.prepare", "Preparing MegaDetector..."),
  "detect.resume": (values) => t("progress.detect.resume", "Continuing where detection stopped: {{done}} of {{total}} images already done", values),
  "detect.run": (values) => t("progress.detect.run", "Running detection on {{images}} images...", values),
  "distance.cancelled": () => t("progress.distance.cancelled", "Distance estimation cancelled"),
  "distance.done": () => t("progress.distance.done", "Distances estimated"),
  "distance.estimate": () => t("progress.distance.estimate", "Estimating distances..."),
  "distance.load": () => t("progress.distance.load", "Loading the depth model..."),
  "download.cached": () => t("progress.download.cached", "Model already cached"),
  "download.done": () => t("progress.download.done", "Download complete"),
  "download.failed": (values) => t("progress.download.failed", "Download failed: {{reason}}", values),
  "download.files": (values) => t("progress.download.files", "Downloading {{files}} files ({{size}} GB)...", values),
  "download.info": (values) => t("progress.download.info", "Fetching repository info for {{repo}}...", values),
  "download.model": (values) => t("progress.download.model", "Downloading {{model}} from HuggingFace...", values),
  "download.relay": () => t("progress.download.relay", "Downloading through the AddaxAI relay..."),
  "download.speed": (values) => t("progress.download.speed", "Downloading model at {{speed}} MB/s", values),
  "download.start": () => t("progress.download.start", "Starting download..."),
  "embedding.collect": () => t("progress.embedding.collect", "Collecting the cards to embed..."),
  "embedding.compute": () => t("progress.embedding.compute", "Computing embeddings..."),
  "embedding.done": (values) => t("progress.embedding.done", "Re-embedded {{detections}} detections across {{deployments}} deployments", values),
  "embedding.doneWithErrors": (values) => t("progress.embedding.doneWithErrors", "{{result}} ({{errors}} errors)", values),
  "embedding.load": () => t("progress.embedding.load", "Loading embedding model..."),
  "embedding.nothing": () => t("progress.embedding.nothing", "No detections to embed"),
  "embedding.start": () => t("progress.embedding.start", "Starting embedding..."),
  "environment.compile": () => t("progress.environment.compile", "Finishing install, compiling files (can take a few minutes)..."),
  "environment.condaDone": () => t("progress.environment.condaDone", "Conda packages installed"),
  "environment.downloadPackages": () => t("progress.environment.downloadPackages", "Downloading packages..."),
  "environment.downloadPython": () => t("progress.environment.downloadPython", "Downloading Python packages..."),
  "environment.finalize": () => t("progress.environment.finalize", "Finalizing environment..."),
  "environment.index": () => t("progress.environment.index", "Loading package index..."),
  "environment.installPackages": () => t("progress.environment.installPackages", "Installing packages..."),
  "environment.installPython": () => t("progress.environment.installPython", "Installing Python packages..."),
  "environment.installed": () => t("progress.environment.installed", "Packages installed successfully"),
  "environment.pythonDone": () => t("progress.environment.pythonDone", "Python packages installed"),
  "environment.ready": () => t("progress.environment.ready", "Environment ready"),
  "environment.resolve": () => t("progress.environment.resolve", "Resolving dependencies..."),
  "environment.start": () => t("progress.environment.start", "Starting package installation..."),
  "environment.wait": (values) => t("progress.environment.wait", "Another rebuild of {{name}} is already running; waiting for it to finish...", values),
  "prepare.already": () => t("progress.prepare.already", "Model already prepared"),
  "prepare.cancelled": () => t("progress.prepare.cancelled", "Model preparation cancelled"),
  "prepare.done": () => t("progress.prepare.done", "Model preparation complete"),
  "prepare.environment": () => t("progress.prepare.environment", "Building environment..."),
  "prepare.installing": (values) => t("progress.prepare.installing", "Installing: {{what}}", values),
  "prepare.start": () => t("progress.prepare.start", "Starting model preparation..."),
  "prepare.weights": () => t("progress.prepare.weights", "Downloading model weights from HuggingFace..."),
  "prepare.weightsDone": () => t("progress.prepare.weightsDone", "Weights downloaded"),
  "recognition.done": () => t("progress.recognition.done", "Recognition files written"),
  "recognition.written": (values) => t("progress.recognition.written", "{{done}}/{{total}} deployment folders written", values),
  "reprocess.deployment": (values) => t("progress.reprocess.deployment", "Processing deployment {{number}}/{{total}}...", values),
  "reprocess.done": (values) => t("progress.reprocess.done", "Settings applied to {{done}} of {{total}} folders ({{updated}} detections updated)", values),
  "reprocess.doneWithSkipped": (values) => t("progress.reprocess.doneWithSkipped", "{{result}}, {{skipped}} skipped", values),
  "reprocess.none": () => t("progress.reprocess.none", "Could not apply settings to any folder"),
  "reprocess.nothing": () => t("progress.reprocess.nothing", "No classifications to process"),
  "reprocess.start": () => t("progress.reprocess.start", "Starting postprocessing..."),
  "run.complete": () => t("progress.run.complete", "Complete"),
  "run.deployment": () => t("progress.run.deployment", "Starting deployment analysis..."),
  "run.frames": (values) => t("progress.run.frames", "Selecting video frames: {{done}}/{{total}}", values),
  "run.images": () => t("progress.run.images", "Preparing images..."),
  "run.load": () => t("progress.run.load", "Loading to database..."),
  "run.merge": () => t("progress.run.merge", "Merging results..."),
  "run.models": () => t("progress.run.models", "Initializing ML models..."),
  "run.processed": (values) => t("progress.run.processed", "Successfully processed {{deployments}} deployments", values),
  "run.refine": () => t("progress.run.refine", "Refining results..."),
  "run.refineCount": (values) => t("progress.run.refineCount", "Refining results: {{done}}/{{total}}", values),
  "run.reuse": () => t("progress.run.reuse", "Detection already finished in the interrupted run, reusing it"),
  "run.save": (values) => t("progress.run.save", "Saving to database: {{done}}/{{total}}", values),
  "run.start": () => t("progress.run.start", "Job started, preparing..."),
  "run.videos": () => t("progress.run.videos", "Preparing videos..."),
  "save.annotated": () => t("progress.save.annotated", "Writing annotated copies"),
  "save.cancelled": () => t("progress.save.cancelled", "Save cancelled by user"),
  "save.complete": () => t("progress.save.complete", "Save outputs complete"),
  "save.count": (values) => t("progress.save.count", "{{part}} ({{done}} / {{total}})", values),
  "save.csv": () => t("progress.save.csv", "Writing CSV"),
  "save.done": () => t("progress.save.done", "Done"),
  "save.readme": () => t("progress.save.readme", "Writing run details"),
  "save.recognition": () => t("progress.save.recognition", "Writing recognition JSON"),
  "save.separate": () => t("progress.save.separate", "Separating files"),
  "save.start": () => t("progress.save.start", "Starting"),
  "save.tsv": () => t("progress.save.tsv", "Writing TSV"),
  "save.xlsx": () => t("progress.save.xlsx", "Writing XLSX"),
  "setup.done": () => t("progress.setup.done", "Install complete"),
  "setup.start": () => t("progress.setup.start", "Starting install..."),
  "step": (values) => t("progress.step.prefix", "Step {{number}}/{{total}} - {{message}}", values),
  "video.done": () => t("progress.video.done", "Video detection complete"),
  "video.start": () => t("progress.video.start", "Starting video detection..."),
  "video.track": (values) => t("progress.video.track", "Tracking frame {{current}}/{{total}}", values),
};

/** The line to show for a message of the backend. */
export function progressText(message: string, step?: ProgressStep | null): string {
  const text = step && TEXTS[step.code];
  if (!text) return message;
  const values: Values = {};
  for (const [name, value] of Object.entries(step.values)) {
    if (typeof value === "number") values[name] = formatNumber(value);
    else if (typeof value === "string") values[name] = value;
    else values[name] = progressText("", value);
  }
  return text(values);
}

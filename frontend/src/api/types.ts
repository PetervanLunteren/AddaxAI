/**
 * TypeScript types for API requests and responses.
 *
 * Following DEVELOPERS.md principles:
 * - Type hints everywhere
 * - Matches backend Pydantic schemas
 */

// Project types

/**
 * Workflow mode for a project.
 *
 * - `research`: the full project workspace with Sites, Deployments,
 *   Insights, Exports. Default for new projects created via the
 *   Research projects flow.
 * - `folder_run`: the legacy-style point-at-a-folder workflow.
 *   Hidden from the Research projects list; surfaced separately on
 *   the home screen.
 */
export type ProjectMode = "folder_run" | "research";

/** Which media a NEW analysis reads off disk. Mirrors the backend's
 *  MediaFilter Literal (api/schemas/project.py). Inference-time: it can never
 *  add files an earlier analysis skipped. */
export type MediaFilter = "all" | "images" | "videos";

/** A custom SpeciesNet taxa list (.csv), run instead of a country. Mirrors
 *  the backend's TaxaMapping (api/schemas/project.py); the rows come back
 *  from `modelsApi.readTaxaList` already checked and lowercased. */
export interface TaxaMapping {
  file_name: string;
  /** The file as it was read, for Download. Labels come from `rows` only. */
  text: string;
  rows: { latin: string; label: string }[];
}

export interface ProjectCreate {
  name: string;
  description?: string | null;
  detection_model_id: string;
  classification_model_id: string | null;
  embedding_model_id: string | null;
  excluded_classes: string[];
  taxa_mapping?: TaxaMapping | null;
  shortcut_labels: Record<string, { value: string; category?: string; label: string | null }>;
  country_code?: string | null;
  state_code?: string | null;
  /** IANA timezone name, e.g. "Europe/Amsterdam". Optional: omit/null to
   *  let the backend auto-derive it from the first site's coordinates. */
  timezone?: string | null;
  video_fps: number;
  media_filter: MediaFilter;
  counting_threshold: number;
  classification_gate: number;
  sequence_smoothing: boolean;
  smoothing_strength: string;
  taxonomic_rollup: boolean;
  independence_interval: number;
  min_cluster_size: number;
  min_samples: number;
  detection_batch_size: number | null;
  classification_batch_size: number | null;
  embedding_batch_size: number | null;
  detection_augment: boolean;
  detection_image_size: number | null;
  mode?: ProjectMode;
  folder_run_state?: Record<string, unknown> | null;
}

export interface ProjectUpdate {
  name?: string | null;
  description?: string | null;
  detection_model_id?: string | null;
  classification_model_id?: string | null;
  embedding_model_id?: string | null;
  excluded_classes?: string[] | null;
  /** null removes the list; left out keeps it. */
  taxa_mapping?: TaxaMapping | null;
  shortcut_labels?: Record<string, { value: string; category?: string; label: string | null }> | null;
  country_code?: string | null;
  state_code?: string | null;
  /** IANA timezone name, optional on update. */
  timezone?: string | null;
  video_fps?: number | null;
  media_filter?: MediaFilter | null;
  counting_threshold?: number | null;
  classification_gate?: number | null;
  sequence_smoothing?: boolean | null;
  smoothing_strength?: string | null;
  taxonomic_rollup?: boolean | null;
  independence_interval?: number | null;
  min_cluster_size?: number | null;
  min_samples?: number | null;
  detection_batch_size?: number | null;
  classification_batch_size?: number | null;
  embedding_batch_size?: number | null;
  detection_augment?: boolean | null;
  detection_image_size?: number | null;
  /** Promotion sets this to "research". */
  mode?: ProjectMode | null;
  folder_run_state?: Record<string, unknown> | null;
}

export interface ProjectResponse {
  id: string;
  name: string;
  description: string | null;
  detection_model_id: string;
  classification_model_id: string | null;
  embedding_model_id: string | null;
  excluded_classes: string[];
  taxa_mapping: TaxaMapping | null;
  shortcut_labels: Record<string, { value: string; category?: string; label: string | null }>;
  country_code: string | null;
  state_code: string | null;
  /** IANA timezone name, or null when unset (auto-derives from site coords). */
  timezone: string | null;
  video_fps: number;
  media_filter: MediaFilter;
  counting_threshold: number;
  classification_gate: number;
  sequence_smoothing: boolean;
  smoothing_strength: string;
  taxonomic_rollup: boolean;
  independence_interval: number;
  min_cluster_size: number;
  min_samples: number;
  detection_batch_size: number | null;
  classification_batch_size: number | null;
  embedding_batch_size: number | null;
  detection_augment: boolean;
  detection_image_size: number | null;
  postprocessing_settings_hash: string | null;
  thumbnail_path: string | null;
  created_at_utc: string;
  updated_at_utc: string;
  mode: ProjectMode;
  folder_run_state: Record<string, unknown> | null;
}

export interface ProjectWithStats extends ProjectResponse {
  site_count: number;
  deployment_count: number;
  file_count: number;
  observation_count: number;
  trap_nights: number;
}

// Custom label types
export interface CustomLabelResponse {
  id: string;
  name: string;
  level: string;
  /** False when creating returned the model's or a builtin row of the name. */
  is_custom: boolean;
  taxon_class: string | null;
  taxon_order: string | null;
  taxon_family: string | null;
  taxon_genus: string | null;
  taxon_species: string | null;
}

export interface CustomLabelUpdate {
  name?: string | null;
  taxon_class?: string | null;
  taxon_order?: string | null;
  taxon_family?: string | null;
  taxon_genus?: string | null;
  taxon_species?: string | null;
}

export interface GBIFSuggestion {
  gbif_key: number;
  scientific_name: string;
  canonical_name: string;
  rank: string;
  taxon_class: string | null;
  taxon_order: string | null;
  taxon_family: string | null;
  taxon_genus: string | null;
  taxon_species: string | null;
}

// Site types
export interface SiteCreate {
  project_id: string;
  name: string;
  latitude?: number | null;
  longitude?: number | null;
  elevation_m?: number | null;
  habitat_type?: string | null;
  notes?: string | null;
  tags?: Record<string, string> | null;
}

export interface SiteUpdate {
  name?: string | null;
  latitude?: number | null;
  longitude?: number | null;
  elevation_m?: number | null;
  habitat_type?: string | null;
  notes?: string | null;
  tags?: Record<string, string> | null;
}

export interface SiteResponse {
  id: string;
  project_id: string;
  name: string;
  latitude: number | null;
  longitude: number | null;
  elevation_m: number | null;
  habitat_type: string | null;
  notes: string | null;
  tags: Record<string, string>;
  created_at_utc: string;
}

export interface SiteWithStats extends SiteResponse {
  deployment_count: number;
}

export interface SiteFileCounts {
  total: number;
  images: number;
  videos: number;
}

export interface SiteTopSpecies {
  label: string;
  common_name: string | null;
  scientific_name: string | null;
  count: number;
}

/** Counts per detector class, by the class's own name ("animal", "fish",
 *  "person"), largest first, classes with nothing left out, plus the
 *  empty files. Shared by the info sheets and the dashboard's Files tile. */
export interface ClassCounts {
  classes: Record<string, number>;
  empty: number;
}

export interface SiteVerification {
  verified: number;
  total: number;
}

export interface SiteInfo {
  site_id: string;
  name: string;
  latitude: number;
  longitude: number;
  elevation_m: number | null;
  habitat_type: string | null;
  notes: string | null;
  tags: Record<string, string>;
  deployment_count: number;
  files: SiteFileCounts;
  total_size_bytes: number;
  verification: SiteVerification;
  sequence_count: number;
  observation_count: number;
  detection_categories: ClassCounts;
  top_species: SiteTopSpecies[];
  /** Sum of per-deployment (end - start + 1) days. Null when any
   * deployment is open-ended or the site has no deployments. */
  trap_nights: number | null;
  observation_rate_per_100_trap_nights: number | null;
  first_captured_at_local: string | null;
  last_captured_at_local: string | null;
}

/** One row in DeploymentResponse.warnings — something non-fatal the run
 * has to admit to.
 *
 * Usually a file the pipeline skipped, in which case `path` is set
 * (relative or absolute depending on which phase recorded it) and
 * `reason` carries the decoder's own words. A warning can also be about
 * the run rather than a file, like a processing step that did not
 * complete; those carry `message` and no path, so both are optional. */
export interface DeploymentWarning {
  type:
    | "missing_timestamp"
    | "video_processing_failure"
    | "video_frames_failed"
    | "smoothing_failed"
    | string;
  path?: string;
  reason?: string;
  message?: string;
}

// Deployment types
export interface DeploymentResponse {
  id: string;
  project_id: string;
  /** Null means the deployment has no camera site assigned
   * (deployment-agnostic batch, unknown location, or data spanning
   * multiple sites). Features that need GPS skip null-site rows. */
  site_id: string | null;
  folder_path: string | null;
  folder_status: "valid" | "needs_relink";
  last_validated_at_utc: string | null;
  start_date_local: string;
  end_date_local: string | null;
  camera_model: string | null;
  camera_serial: string | null;
  notes: string | null;
  tags: Record<string, string>;
  datetime_offset_seconds: number | null;
  /** The subfolders are dependent cameras: sequences cluster
   * across them and effort counts once. */
  paired_cameras: boolean;
  /** Per-camera seconds on top of datetime_offset_seconds, keyed by
   * subfolder name. Paired cameras only; {} when none. */
  camera_offsets: Record<string, number>;
  created_at_utc: string;
  /** Non-fatal issues from this deployment's analysis run. Null when
   * the run had nothing to flag. */
  warnings: DeploymentWarning[] | null;
}

export interface DeploymentUpdate {
  /** Null clears the site (user moved deployment to a site-less batch). */
  site_id?: string | null;
  start_date_local?: string | null;
  end_date_local?: string | null;
  camera_model?: string | null;
  camera_serial?: string | null;
  notes?: string | null;
  tags?: Record<string, string> | null;
  datetime_offset_seconds?: number | null;
  /** Changing it regroups the deployment's sequences at once. */
  paired_cameras?: boolean;
  /** Changing a camera's offset shifts that subfolder and regroups. */
  camera_offsets?: Record<string, number>;
}

export interface BulkRelinkItem {
  deployment_id: string;
  new_folder_path: string;
}

export interface BulkRelinkRequest {
  replacements: BulkRelinkItem[];
}

export interface BulkRelinkResultItem {
  deployment_id: string;
  success: boolean;
  files_rewritten: number;
  mismatches: string[];
}

export interface BulkRelinkResponse {
  results: BulkRelinkResultItem[];
}

export interface GroupBrokenItem {
  id: string;
  folder_path: string;
}

export interface GroupBrokenRequest {
  items: GroupBrokenItem[];
}

export interface GroupBrokenGroup {
  prefix: string;
  existing_parent: string | null;
  suggested_path: string | null;
  items: GroupBrokenItem[];
}

export interface GroupBrokenResponse {
  groups: GroupBrokenGroup[];
}

export interface DeploymentStatsOnly {
  file_count: number;
  sequence_count: number;
  detection_count: number;
  distance: DistanceStatus;
}

/** Where a deployment stands with distance estimation. The rules are in
 * backend/app/api/crud/distance_estimate.py. */
export interface DistanceStatus {
  status: "none" | "to_estimate" | "estimated";
  /** Files with a box that counts and has no distance yet. */
  missing_files: number;
  /** Files with such a box that are not the shape of the reference image:
   *  they cannot be measured, and no run takes them. */
  other_shape_files: number;
}

export interface DeploymentFileCounts {
  total: number;
  images: number;
  videos: number;
}

export interface DeploymentTopSpecies {
  label: string;
  common_name: string | null;
  scientific_name: string | null;
  count: number;
}

export interface DeploymentVerification {
  verified: number;
  total: number;
}

export interface DeploymentInfo {
  deployment_id: string;
  folder_path: string | null;
  paired_cameras: boolean;
  /** Null when the deployment has no camera site assigned. */
  site_id: string | null;
  /** Null when the deployment has no camera site assigned. */
  site_name: string | null;
  start_date_local: string;
  end_date_local: string | null;
  files: DeploymentFileCounts;
  /** Sum of File.size_bytes across files in this deployment. */
  total_size_bytes: number;
  verification: DeploymentVerification;
  sequence_count: number;
  /** Sum of SequenceObservation.max_n across all sequences in this deployment. */
  observation_count: number;
  detection_categories: ClassCounts;
  top_species: DeploymentTopSpecies[];
  /** Subfolder-aware effort (paired cameras count once). Null when the
   * deployment has no dated files. */
  trap_nights: number | null;
  /** observations / trap_nights * 100. Null when trap_nights is null or 0. */
  observation_rate_per_100_trap_nights: number | null;
  /** Null when no detections pass the threshold-with-verified filter. */
  mean_detection_confidence: number | null;
  /** Null when no detection has a classification label. */
  mean_classification_confidence: number | null;
  first_captured_at_local: string | null;
  last_captured_at_local: string | null;
  /** Non-fatal issues from this deployment's analysis run, persisted on
   * the deployment so they survive queue cleanup. Null when the run
   * had nothing to flag. */
  warnings: DeploymentWarning[] | null;
}

export interface SplitPreviewTarget {
  folder_path: string;
  name: string;
  image_count: number;
  video_count: number;
}

export interface SplitPreview {
  original_folder: string | null;
  depth: number;
  max_depth: number;
  can_decrease: boolean;
  can_increase: boolean;
  targets: SplitPreviewTarget[];
  /** Non-null when the split cannot proceed. UI shows it, disables OK. */
  blocked_reason: string | null;
}

export interface SplitResponse {
  created_deployment_ids: string[];
  message: string;
}

// ML Model Status
export type ModelStatus = "ready" | "needs_weights" | "needs_env" | "needs_both";

export interface ModelStatusResponse {
  model_id: string;
  friendly_name: string;
  weights_ready: boolean;
  env_ready: boolean;
  weights_size_mb: number | null;
  status: ModelStatus;
}

export interface ModelPrepareResponse {
  model_id: string;
  message: string;
  task_id: string;
}

export interface JobResponse {
  id: string;
  type: string;
  status: string;
  progress_current: number;
  progress_total: number | null;
  payload: Record<string, unknown> | null;
  result: Record<string, unknown> | null;
  error: string | null;
  created_at_utc: string;
  started_at_utc: string | null;
  completed_at_utc: string | null;
}

/** One side of a comparison of two species models: the model and its
 *  species selection, as `POST /api/comparisons` takes it. */
export interface ComparisonSide {
  model_id: string;
  excluded_classes: string[];
  country_code: string | null;
  state_code: string | null;
  taxa_rows: { latin: string; label: string }[];
}

export interface ComparisonRequest {
  folder: string;
  model_a: ComparisonSide;
  model_b: ComparisonSide;
}

/** The ranks a label can name, class to species. */
export type ComparisonLevel = "class" | "order" | "family" | "genus" | "species";

/** A label one of the models gave. `ranks` holds only what it names. */
export interface ComparisonLabel {
  label: string;
  common_name: string;
  scientific_name: string;
  ranks: Partial<Record<ComparisonLevel, string>>;
}

export interface ComparisonLevelCounts {
  level: ComparisonLevel;
  named_a: number;
  named_b: number;
  named_both: number;
  agree: number;
}

/** What the two models said about the same box; null is a box without a label. */
export interface ComparisonPair {
  a: ComparisonLabel | null;
  b: ComparisonLabel | null;
  count: number;
  lowest_agreeing_level: ComparisonLevel | null;
  examples: { image: number; box: number; file: string }[];
}

export interface ComparisonResult {
  boxes: number;
  levels: ComparisonLevelCounts[];
  pairs: ComparisonPair[];
  warnings: { type: string; path: string; reason: string }[];
}

// What a file is: the raw detector category of its strongest detection,
// or "blank" when nothing passed. "animal" / "person" / "vehicle" from
// MegaDetector, and whatever else a detector emits ("shark", "fish").
// Not a fixed union: the vocabulary belongs to the model that produced
// the run. The Camtrap DP export translates it back to that standard's
// controlled vocabulary at the boundary; nothing here needs to.
export type ObservationType = string;

// File types
export interface DetectionResponse {
  id: string;
  file_id: string;
  category: string;
  confidence: number;
  /** The analysis run that produced this box, or `null` when a person
   * drew it by hand. That null is the only exact marker of a
   * human-drawn box. No UI rule reads it: a box is a box. It is on the
   * wire for exports and debugging. */
  job_id: string | null;
  /** All four bbox fields are null together for box-less observations
   * (a species seen in a video clip without a frame-anchored ROI). For
   * AI-produced and user-drawn detections they are all set. */
  bbox_x: number | null;
  bbox_y: number | null;
  bbox_width: number | null;
  bbox_height: number | null;
  label: string | null;
  label_confidence: number | null;
  common_name: string | null;
  scientific_name: string | null;
  label_taxonomy_id: string | null;
  classification_method: string | null;
  frame_number: number | null;
  verified: boolean;
  verified_at_utc: string | null;
  /** The track this box belongs to: the tracker's, or the one-frame
   * track a box drawn on a clip gets; null for images and untracked
   * videos. A verdict on any box of a track reaches them all. */
  track_id: string | null;
  /** Metres from the camera, the third line of the box label. Null when
   * not estimated; 25 (`MAX_M`) means "25 m or more". */
  distance_m: number | null;
}

/** One detection a tracker followed through a video: an animal, a
 * person or a vehicle. The box on `representative_frame_number` is the
 * track's card; `/image?frame=` decodes any frame of the clip. */
export interface TrackResponse {
  id: string;
  track_key: number;
  start_frame: number;
  end_frame: number;
  frame_count: number;
  max_confidence: number;
  representative_frame_number: number;
}

/** One box as it was before an action. Mirrors
 * `backend/app/api/schemas/undo.py`. No taxonomy id: the server
 * re-derives it from the label on restore. */
export interface DetectionState {
  detection_id: string;
  category: string;
  label: string | null;
  label_confidence: number | null;
  scientific_name: string | null;
  common_name: string | null;
  classification_method: string | null;
  verified: boolean;
  verified_at_utc: string | null;
}

/** A file's sign-off as it was before an action. */
export interface FileState {
  file_id: string;
  verified: boolean;
  verified_at_utc: string | null;
}

/** Everything an action changed, as it was before. Every undoable
 * action returns one as `before`; `POST /api/undo` takes it back. */
export interface UndoSnapshot {
  detections: DetectionState[];
  files: FileState[];
}

/** What the bulk verify / relabel endpoints answer. */
export interface BulkResult {
  updated_count: number;
  before: UndoSnapshot;
}

export interface FileResponse {
  id: string;
  deployment_id: string;
  file_path: string;
  file_type: string;
  file_format: string;
  size_bytes: number | null;
  width_px: number | null;
  height_px: number | null;
  /** ISO 8601 with the project's local UTC offset, e.g. "2026-04-14T07:30:00+02:00". */
  captured_at_local: string;
  created_at_utc: string;
  best_frame_number: number | null;
  best_frame_path: string | null;
  frame_rate: number | null;
  /** Clip length in seconds, stored at ingest; null for images and for
   *  videos analysed before it was stored. */
  duration_seconds: number | null;
  observation_type: ObservationType;
  verified: boolean;
  verified_at_utc: string | null;
  notes: string | null;
  favorited: boolean;
  flagged: boolean;
  flagged_at_utc: string | null;
  source_video_id: string | null;
  source_frame_number: number | null;
}

/** Which boxes a file comes with (see `fileQueryOptions`). */
export type FileScope = "all" | "cards";

/** The most boxes of one species in any one frame of the file, the
 * file's MaxN, computed in the backend at the counting threshold.
 * `frame_number` is the first frame that reached it, null for a photo. */
export interface MaxAtOnce {
  label_taxonomy_id: string | null;
  label: string | null;
  category: string;
  count: number;
  frame_number: number | null;
}

export interface FileWithDetections extends FileResponse {
  /** The boxes of the scope the file was fetched in. */
  detections: DetectionResponse[];
  max_at_once: MaxAtOnce[];
  /** The animals a tracker followed through this video; empty for images
   * and untracked videos. */
  tracks: TrackResponse[];
  /** The camera (subfolder) of a paired deployment this file came from.
   * Null for unpaired deployments and root-level files. */
  camera?: string | null;
}

// Shared verify-tab filter type. Binary (plus "all"): a sequence is
// verified when all its MaxN frames are verified (blank sequences fall
// back to "any file verified"); a file is verified when File.verified
// is true; an observation is verified when Detection.verified is true.
export type VerificationFilter =
  | "all"
  | "verified"
  | "unverified";

export type FlaggedFilter = "all" | "flagged" | "not_flagged";
export type FavoritedFilter = "all" | "favorited" | "not_favorited";
/** "show_only" = empties only, "hide" = no empties, "all" = both. */
export type EmptyFilter = "all" | "show_only" | "hide";

/** Sort modes shared across the verify tabs.
 *
 * The Sequences / Files galleries use `newest` / `oldest` / `random`; the
 * Observations grid uses `similarity` / `sequences` (see `LabelSort`). */
export type VerifySort =
  | "newest"
  | "oldest"
  | "random"
  | "similarity"
  | "sequences"
  // Files tab only. Orders by file path, which groups one camera's
  // photos together because the path starts with its folder.
  | "path";

export interface SequenceFilterParams {
  site_ids?: string[];
  date_from?: string;
  date_to?: string;
  labels?: string[];
  verification?: VerificationFilter;
  flagged?: FlaggedFilter;
  favorited?: FavoritedFilter;
  empty?: EmptyFilter;
  /** Detector confidence (Detection.confidence) range. Min handle is
   *  clamped client-side at the project's counting_threshold. */
  min_confidence?: number;
  max_confidence?: number;
  /** Classifier confidence (Detection.label_confidence) range. NULL
   *  classifications are excluded once either bound is set. */
  min_label_confidence?: number;
  max_label_confidence?: number;
  /** Sort mode. Default "newest". `random` requires `seed` for stable
   *  ordering across pagination and modal navigation. */
  sort?: VerifySort;
  seed?: number;
}

/** Everything about the labels a project has, in one request that
 *  changes only when labels change, so every page shares it. */
export interface SequenceFilterOptions {
  labels: string[];
  date_range: { min: string; max: string } | null;
  scientific_labels?: Record<string, string>;
  common_labels?: Record<string, string>;
  /** Lowest classification confidence among the labels' boxes, the
   * data-driven clamp for the cls range slider. Null when nothing is
   * classified. */
  min_label_confidence?: number | null;
  /** Colour per label, keyed by taxonomy id and lowercased name. */
  label_colors: Record<string, string>;
  /** The label filter tree, without counts. Null when the project has
   * no labels: the filter then shows a flat list. */
  label_tree: LabelTree | null;
}

// MaxN frame reference
export interface MaxNFrame {
  file_id: string;
  label: string | null;
  label_taxonomy_id: string | null;
  max_n: number;
  /** Human-authoritative count (`human_count` if set, else `max_n`). */
  effective_count: number;
  /** The frame of the file the MaxN was counted on and the camera-local
   * time it stands for; both null for a photo and for rows from before
   * the frame was recorded. */
  max_n_frame_number: number | null;
  max_n_time: string | null;
}

/** One cohort row of a sequence's count list (the Counts-page count editor).
 *  A human-only row (a species the AI missed, or a cohort split off by
 *  hand) has `max_n: 0`. The demographics are null until set; their
 *  values come from `lib/observation-attributes.ts`. */
export interface SequenceObservationItem {
  id: string;
  category: string;
  label: string | null;
  label_taxonomy_id: string | null;
  common_name: string | null;
  scientific_name: string | null;
  max_n: number;
  effective_count: number;
  sex: string | null;
  life_stage: string | null;
  behavior: string | null;
  /** Where and when the AI's MaxN was counted (file, frame for a video,
   * camera-local time) and when the species was first seen in the sequence.
   * All null on a human-only row; times null without capture times. */
  max_n_file_id: string | null;
  max_n_frame_number: number | null;
  max_n_time: string | null;
  first_arrival_time: string | null;
}

/** One cohort as "Same as last" copies it: a species, its count and the
 *  demographics of the individuals on that row. */
export interface HumanObservationRow {
  category: string;
  count: number;
  label: string | null;
  label_taxonomy_id: string | null;
  sex: string | null;
  life_stage: string | null;
  behavior: string | null;
}

/** Partial update of a row's demographics: a missing key leaves the field
 *  alone, null clears it. */
export interface ObservationAttributesPatch {
  sex?: string | null;
  life_stage?: string | null;
  behavior?: string | null;
}

// Sequence types
export interface SequenceSummary {
  id: string;
  deployment_id: string;
  /** ISO 8601 with the project's local UTC offset. */
  sequence_start_local: string | null;
  sequence_end_local: string | null;
  file_count: number;
  thumbnail_file_id: string | null;
  /** Up to four file IDs picked by the backend for the sequence-card collage:
   *  one frame per dominant species first, then padded by max detection
   *  confidence. Empty when the sequence has no files. */
  collage_file_ids: string[];
  max_n_frames: MaxNFrame[];
  site_name: string | null;
  labels: string[];
  scientific_labels?: Record<string, string>;
  common_labels?: Record<string, string>;
  observation_type: string;
  observation_types: string[];
  image_count: number;
  frame_count: number;
  video_count: number;
  verified_count: number;
  total_count: number;
  verified_maxn_count: number;
  total_maxn_count: number;
  /**
   * Human confirmation of the sequence's species and counts (stored on
   * Sequence.confirmed, the "Confirm" action on the Observations page).
   * Drives the corner confirmed badge on sequence cards.
   */
  is_confirmed: boolean;
  any_file_flagged: boolean;
  any_file_favorited: boolean;
}

export interface SequenceWithFiles {
  id: string;
  deployment_id: string;
  /** ISO 8601 with the project's local UTC offset. */
  sequence_start_local: string | null;
  sequence_end_local: string | null;
  file_count: number;
  max_n_frames: MaxNFrame[];
  /** Human confirmation of the species and counts ("Confirm" action). */
  confirmed: boolean;
  /** Per-species count list (AI + human-only), highest count first. */
  observations: SequenceObservationItem[];
  /** A person's free text about the visit. */
  notes: string | null;
  created_at_utc: string;
  site_name: string | null;
  files: FileWithDetections[];
}

/** The sequences that pass a filter, and how many of them are confirmed. */
export interface SequenceCounts {
  count: number;
  /** Sequences the user has confirmed (Sequence.confirmed). */
  confirmed: number;
}

/** What a reprocess must keep: confirmed sequences and verified cards. */
export interface SequenceVerificationStats {
  sequences_confirmed: number;
  sequences_total: number;
  total_detections: number;
  verified_detections: number;
}

export interface AdjacentSequencesResponse {
  previous_id: string | null;
  next_id: string | null;
  next_unconfirmed_id: string | null;
  current_index: number;
  total_count: number;
}

// Detection create/update types
export interface DetectionCreate {
  file_id: string;
  /** Only for a detector class the person picked. Without it the server
   *  gives the box the project detector's primary class. */
  category?: string;
  bbox_x: number;
  bbox_y: number;
  bbox_width: number;
  bbox_height: number;
  label?: string | null;
  /** Anchors the new box to a frame for videos (so the overlay still
   * renders it). Null for images. */
  frame_number?: number | null;
}

export interface DetectionUpdate {
  category?: string;
  bbox_x?: number;
  bbox_y?: number;
  bbox_width?: number;
  bbox_height?: number;
  label?: string | null;
  label_confidence?: number | null;
}

// Model Info types (for UI dropdowns)
export interface ExampleImage {
  url: string;
  credit: string;
}

export interface ModelInfo {
  model_id: string;
  friendly_name: string;
  emoji?: string | null;
  type: "detection" | "classification" | "embedding";
  description: string;
  description_short?: string | null;
  developer?: string | null;
  owner?: string | null;
  info_url?: string | null;
  citation?: string | null;
  license?: string | null;
  min_app_version?: string | null;
  /** The environment the model runs in. "ultralytics" means it runs on
   *  the AGPL ultralytics package: the model sheet says so, and preparing
   *  it asks for the licence step first. `null` on the "none" entries. */
  env?: string | null;
  embedding_dim?: number | null;
  /** Where a species model's boxes come from; absent means "detector".
   *  Read through `boxesFrom` in `lib/box-source.ts`, which says what
   *  each value means and which rows it greys out. */
  boxes_from?: "detector" | "full_image" | "self";
  /** Sample training images with credits, at most four; empty when the
   *  model's data is closed. */
  example_images: ExampleImage[];
  /** What a detector finds, from the catalog. `null` for classifiers,
   *  whose classes come from their taxonomy, and for embedders. */
  classes?: string[] | null;
  /** What footage a detector is for: "camera_trap" or "underwater".
   *  `null` for classifiers and embedders. */
  domain?: string | null;
  /** "YYYY-MM" the developer released this version. `null` when unknown. */
  release_date?: string | null;
  /** Geographic region the cls model is trained for. Drives the
   *  grouping in classification dropdowns. `null` for detection /
   *  embedding models, and for any cls manifest not yet annotated. */
  region?:
    | "global"
    | "africa"
    | "americas"
    | "asia"
    | "europe"
    | "oceania"
    | null;
  // Per-pipeline default batch sizes the worker will use when the project's
  // batch_size override is null. Used to label the "Default" option in the
  // Performance card. Same numbers for every model in the same pipeline.
  default_batch_size_gpu: number;
  default_batch_size_cpu: number;
}

// Taxonomy types
export interface TaxonomyNode {
  id: string;
  name: string;
  level: number;
  children: TaxonomyNode[];
  selected: boolean;
  annotation?: string;
  count?: number;
  child_count?: number;
}

export interface TaxonomyResponse {
  tree: TaxonomyNode[];
  all_classes: string[];
}

/** Every label a project has, nested by rank. Its counts come
 *  separately (`LabelCounts`) and go on with `withCounts`. */
export interface LabelTree {
  tree: TaxonomyNode[];
  all_leaf_ids: string[];
}

/** How many of each label a page would show under its filters, keyed
 *  by taxonomy id. A label that is missing counts 0. */
export interface LabelCounts {
  counts: Record<string, number>;
}

// Geofence types
export interface GeofenceResponse {
  has_geofence: boolean;
  countries?: Record<string, string>;
  us_states?: Record<string, string>;
  allowed_labels?: string[];
  excluded_labels?: string[];
  excluded_count?: number;
  total_count?: number;
}

// Observations types (embedding-backed sort + search for the Observations
// verify tab). Filter shape carries site/date/label predicates; the
// underlying cosine-similarity algorithm lives in the subprocess script.
export interface LabelFilters {
  labels?: string[];
  site_ids?: string[];
  date_from?: string;
  date_to?: string;
  min_confidence?: number;
  max_confidence?: number;
  min_label_confidence?: number;
  max_label_confidence?: number;
  category?: string;
  verified?: boolean;
  /** File-level triage marks; omitted means "all". */
  flagged?: "flagged" | "not_flagged";
  favorited?: "favorited" | "not_favorited";
}

/** Sort modes for the Observations (Labels) grid.
 *
 * The dropdown offers `similarity` and `sequences`. `suggestions` is a
 * cohort-grouped review mode reachable only via the toolbar's review
 * pill, never the dropdown. */
export type LabelSort = "similarity" | "sequences" | "suggestions";

export interface SortRequest {
  filters?: LabelFilters;
  sort?: LabelSort;
}

export interface SearchRequest {
  anchor_detection_id: string;
  filters?: LabelFilters;
  limit?: number;
  threshold?: number;
}

export interface CropBbox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface DetectionSummary {
  detection_id: string;
  file_id: string;
  label: string | null;
  /** Taxonomy row id matching `label`. Carried so cohort dividers in
   * the suggestions sort mode can navigate to the existing label
   * filter (keyed on taxonomy id). */
  label_taxonomy_id: string | null;
  label_confidence: number | null;
  common_name: string | null;
  scientific_name: string | null;
  confidence: number;
  category: string;
  verified: boolean;
  classification_method: string | null;
  distance_to_centroid: number | null;
  similarity: number | null;
  neighbor_agreement: number | null;
  neighbor_top_label: string | null;
  neighbor_top_common_name: string | null;
  neighbor_top_scientific_name: string | null;
  site_name: string | null;
  deployment_id: string | null;
  /** ISO 8601 with the project's local UTC offset. */
  captured_at_local: string | null;
  /** Sequence this detection's file belongs to. Drives the "By sequence" sort,
   * the sequence dividers, and the detail modal's sequence strip. Null when
   * sequence clustering has not run for the deployment. */
  sequence_id: string | null;
  /** Start time of `event_id`, naive camera-local. Used as the sequence
   * divider's header label. */
  sequence_start_local: string | null;
  crop_url: string;
  crop_bbox: CropBbox | null;
  /** Video detections carry their frame index; image detections are null. */
  frame_number: number | null;
  /** The animal this card stands for. Null for an image. */
  track_id: string | null;
  /** How many frames the tracker followed this animal through. Drives the
   * badge that opens the track. Larger than the number of cards the track
   * opens to, because the tracker keeps boxes below the counting
   * threshold and the grid does not show those. */
  track_frames: number | null;
  /** File-level triage marks, for the card's corner badge cluster. */
  file_flagged: boolean;
  file_favorited: boolean;
}

/** One frame of a track, as a card in the opened track. `DetectionResponse`
 *  plus where the box sits inside its finished crop, which the card draws
 *  its overlay from. */
export interface TrackDetectionRow extends DetectionResponse {
  crop_bbox: CropBbox | null;
}

/** The animal, and the frames of it a person may act on. Fewer rows than
 *  `track.frame_count`: the tracker keeps boxes below the counting
 *  threshold and the grid does not show those. */
export interface TrackDetectionsResponse {
  file_id: string;
  file_name: string;
  frame_rate: number | null;
  duration_seconds: number | null;
  track: TrackResponse;
  detections: TrackDetectionRow[];
}

export interface SortResponse {
  detections: DetectionSummary[];
  /** Detections the sort returned. Equals `total_loaded` for the
   * similarity and sequence sorts; the suggestions sort narrows to cohort
   * members, so it returns far fewer. Never use this to detect a cap. */
  total_detections: number;
  /** Rows this run actually loaded, i.e. min(total_matching, cap). When
   * `total_matching` exceeds it, the result was capped to the newest
   * subset. */
  total_loaded: number;
  /** Uncapped size of the matching pool. */
  total_matching: number;
}

export interface SearchResponse {
  anchor: DetectionSummary;
  results: DetectionSummary[];
  total_results: number;
  threshold_applied: number;
  /** The pool this search read and the uncapped pool the filters select,
   *  as on `SortResponse`: `total_matching > total_loaded` means capped. */
  total_loaded: number;
  total_matching: number;
}

export interface CohortItem {
  /** Current label on the detections in this cohort (may be null for
   * uncategorised animal detections). */
  current_label: string | null;
  /** Taxonomy row id for `current_label`. Used by the panel's "Review
   * crops" navigation, which targets the existing Observations label
   * filter (keyed on taxonomy id). */
  current_label_taxonomy_id: string | null;
  current_common_name: string | null;
  current_scientific_name: string | null;
  /** Always a strict taxonomic descendant of `current_label`. */
  suggested_label: string;
  suggested_common_name: string | null;
  suggested_scientific_name: string | null;
  /** Detection category ("animal", "person", "vehicle"). Carried so
   * the relabel call can keep the category fixed. */
  category: string | null;
  count: number;
  /** All detection IDs in the cohort, sorted by ascending neighbour
   * agreement so the thumbnail strip leads with the strongest
   * promotion candidates. */
  detection_ids: string[];
}

export interface CohortsResponse {
  cohorts: CohortItem[];
}

/** One file on the Files tab. No detections: the tile fetches the file
 *  detail for its boxes, the same row the viewer opens. */
export interface LabelsFileItem {
  id: string;
  deployment_id: string;
  file_path: string;
  file_type: string;
  captured_at_local: string | null;
  verified: boolean;
  /** Pixel size; the grid shapes its tiles to the page's majority ratio. */
  width_px: number | null;
  height_px: number | null;
  /** Filled only under sort=sequences, for the grid's divider rows. */
  sequence_id: string | null;
}

export interface LabelsFilesResponse {
  /** Uncapped count of matching files, not just this page. */
  total: number;
  /** The confidence the empty filter was judged at. */
  floor: number;
  items: LabelsFileItem[];
  /** Answers `find`: that file's 0-based position in the full ordering,
   *  null when it does not match the filters. Absent unless asked. */
  find_index?: number | null;
}

export interface LabelsFilesParams {
  site_ids?: string[];
  date_from?: string;
  date_to?: string;
  verification?: VerificationFilter;
  /** "show_only" = files where nothing passes the floor, "hide" = files
   *  where something does, "all" (the default) = both. */
  empty?: EmptyFilter;
  /** Label taxonomy IDs; files with at least one visible box of these. */
  labels?: string[];
  min_confidence?: number;
  max_confidence?: number;
  min_label_confidence?: number;
  max_label_confidence?: number;
  sort?: "path" | "sequences" | "newest" | "oldest" | "random";
  seed?: number | null;
  skip?: number;
  limit?: number;
  /** File id whose position in the full ordering to report back. */
  find?: string;
  /** File-level triage marks; omitted or "all" means no filter. */
  flagged?: FlaggedFilter;
  favorited?: FavoritedFilter;
}

export interface LabelsProgress {
  /** Passing detections plus one per empty file: one bar for the page. */
  total_labels: number;
  verified_labels: number;
  /** The two halves of that bar. */
  crop_labels: number;
  crop_labels_verified: number;
  empty_labels: number;
  empty_labels_verified: number;
  /** Every file in scope and how many are signed off, for the Files tab's
   *  chip. Overlaps with crop_labels on purpose: Files lists files with
   *  boxes too. */
  files: number;
  files_verified: number;
}

export interface LabelStatsResponse {
  total_detections: number;
  verified_detections: number;
  embedded_detections: number;
  missing_embeddings: number;
  embedding_model_id: string | null;
  embedding_dimension: number | null;
}

export interface MissingModel {
  model_id: string;
  friendly_name: string;
  emoji: string;
  category: "detection" | "classification" | "embedding" | "unknown";
  needs_weights: boolean;
  needs_env: boolean;
}

/** A model to set up, and what its setup will do: what the setup window
 * takes, for a project's models and for the depth model alike. */
export type SetupModel = Pick<
  MissingModel,
  "model_id" | "friendly_name" | "emoji" | "needs_weights" | "needs_env"
>;

export interface ProjectModelReadiness {
  ready: boolean;
  missing: MissingModel[];
}

// ---------------------------------------------------------------------------
// CSV bulk import (sites and deployments)
// ---------------------------------------------------------------------------

/**
 * One thing the user has to fix before an import can go ahead.
 *
 * `message` is a constant string from the backend, never interpolated with
 * the offending value: that is what lets the dialog group rows sharing a
 * mistake into one line. The value itself is in `value`.
 */
export interface CsvImportProblem {
  /** Line number as a spreadsheet shows it. Null for problems about the
   * whole file, which the backend sorts first. */
  row: number | null;
  column: string | null;
  message: string;
  value: string | null;
}

/** Dry run of a CSV. Empty `problems` means the same file can be imported. */
export interface CsvImportPreview<TRow> {
  rows: TRow[];
  problems: CsvImportProblem[];
}

/** Outcome of a real import. `imported` is 0 whenever `problems` is not
 * empty: the import is all or nothing. */
export interface CsvImportResult {
  imported: number;
  problems: CsvImportProblem[];
}

export interface SiteImportRow {
  row: number;
  name: string;
  latitude: number;
  longitude: number;
  elevation_m: number | null;
  habitat_type: string | null;
  notes: string | null;
  /** From the tag:<name> columns. Empty when the file has none. */
  tags: Record<string, string>;
}

export interface DeploymentImportRow {
  row: number;
  folder: string;
  site: string | null;
  notes: string | null;
  paired_cameras: boolean;
  tags: Record<string, string>;
  image_count: number;
  video_count: number;
}

// --- Distance estimation: the reference of a deployment ---------------
// Mirrors backend/app/api/schemas/distance.py.

/** A photo (`frame` null) or one frame of a video. */
export interface DistancePicture {
  file_id: string;
  frame: number | null;
}

/** A spot at a known distance, as fractions of the picture. */
export interface DistancePoint extends DistancePicture {
  x: number;
  y: number;
  distance_m: number;
}

export interface DistanceReferenceInput {
  reference: DistancePicture;
  points: DistancePoint[];
}

export interface DistancePointFit {
  fitted_m: number;
  /** Fitted minus known when the other points have to predict this one. */
  left_out_error_m: number;
}

export interface DistanceFit {
  slope: number;
  intercept: number;
  points: DistancePointFit[];
  /** Shown as "average error": the mean size of the leave-one-out errors. */
  expected_error_m: number;
}

export interface DistanceReference extends DistanceReferenceInput {
  fit: DistanceFit;
}

/** Where to write the distance of a line of the lines picture: a point
 *  on the line, as fractions of the picture. */
export interface DistanceLineLabel {
  distance_m: number;
  x: number;
  y: number;
}

export interface DistanceCheckResponse {
  fit: DistanceFit;
  line_labels: DistanceLineLabel[];
  /** PNG data URLs on the depth model's grid, to stretch over the photo:
   *  the model's depth as colours, without metres, and the distance lines
   *  from the points. */
  depth_picture: string;
  lines_picture: string;
}

export interface DistanceReferenceState {
  reference: DistanceReference | null;
  proposed: DistancePicture | null;
  paired_cameras: boolean;
}

export interface DistanceFileItem {
  id: string;
  file_type: "image" | "video";
  captured_at_local: string | null;
  /** Nothing on it, as the analysis sees it. */
  empty: boolean;
  /** Taken in the hours the app proposes a reference frame from. */
  midday: boolean;
}

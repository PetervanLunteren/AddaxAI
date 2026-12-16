import { t } from "i18next";
import {
  DEFAULT_CLASSIFICATION_GATE,
  DEFAULT_COUNTING_THRESHOLD,
  formatConfidencePct,
} from "./confidence";

/**
 * Base captions for settings that appear in BOTH the folder-run wizard and the
 * project settings page. One source of truth so the two surfaces stay in sync
 * (they had drifted: e.g. smoothing was one sentence in one place and a long
 * paragraph in the other).
 *
 * Each surface may append a short context note. Project settings change data
 * after a run, so it adds timing notes ("applies retroactively" / "new
 * analyses only"); the folder-run wizard sets everything before the single
 * run, so it uses the base caption alone.
 */
export const SETTING_CAPTIONS = {
  // The three rows above Advanced used to be written inline in each form,
  // and the folder run and project settings had drifted to two wordings
  // each. One home, like the rest.
  folder:
    t("settings.caption.folder", "The folder with the images or videos you want to analyse. Subfolders are included."),
  // True for every kind of species model: one that classifies a
  // detector's crops, one that reads the whole photo and one that finds
  // the animals itself.
  classificationModel: t("settings.caption.classifier", "Identifies the species in each image or video."),
  embeddingModel:
    t("settings.caption.embedding", "Creates a visual fingerprint of each animal, used to sort and search by similarity in the Labels section. Optional."),
  // Detector row caption. True for every detector: MegaDetector finds
  // animals, people and vehicles, SharkTrack sharks and rays, the fish
  // detector fish, so it names none of those classes.
  detectionModel: t("settings.caption.detector", "Finds the animals in each image or video frame."),
  // Two things this wording has to do at once. It must say how far the
  // setting reaches, because the Detection confidence filter under More
  // filters looks almost identical and reaches nowhere. And it must stay
  // true in a folder run, which has no dashboard, no charts and no
  // counts.csv: there it reaches the grid, the two saved tables and the
  // separated / annotated media. "The results the app shows and saves"
  // covers both modes without a branch. The empty sentence is the one
  // consequence people meet first, and it is worded like the note on the
  // Files tab so the two read as one idea rather than two rules.
  detectionThreshold:
    t(
    "settings.caption.threshold",
    "Detections below this score are treated as noise: hidden from the grids, and left out of the results the app shows and saves. A file with no detection above this score counts as empty. Verified ones always count. The default is {{percent}}.",
    { percent: formatConfidencePct(DEFAULT_COUNTING_THRESHOLD) },
  ),
  classificationGate:
    t(
    "settings.caption.gate",
    "Detections below this confidence skip the species and similarity models and label review, but are still saved and exported. The default is {{percent}}.",
    { percent: formatConfidencePct(DEFAULT_CLASSIFICATION_GATE) },
  ),
  // Replaces the caption of the detection settings when the chosen
  // classifier is a full-image model (the detector row itself shows
  // NoDetectorNotice). Said in words on
  // the greyed row itself, because a user who does not know this spends
  // an afternoon on sliders that cannot change anything.
  fullImageClassifier:
    t("settings.caption.fullImage", "This model classifies the whole photo, so no detector runs. This setting does not apply."),
  // On the classification batch size row of a species model that
  // detects by itself: there are no crops to classify, so that number is
  // never read.
  selfDetectingBatchSize:
    t("settings.caption.selfDetecting", "This model names the species while it detects, so this setting does not apply."),
  mediaFilter:
    t("settings.caption.mediaFilter", "Which files the AI looks at. Files left out are not analysed and do not appear in the results. Images and videos is the default."),
  // Two facts, the default and what going lower costs, nothing more. The
  // cost is linear. Going lower costs review time, not counts: MaxN reads
  // per frame and does not lean on tracks, so never write "counts get
  // worse" here. Higher is not more accurate either: TRACKING_BENCHMARK_RESULTS.md
  // has MaxN falling from 66% exact at 0.5 fps to 48% at 12 without the
  // filter, and above 3 fps is unmeasured with it, so never write "more is
  // better". How the tracker links frames belongs in the guides, and in
  // particular the two-second rule stays out: `track_buffer` is scaled by
  // the frame rate (`tracking_script.py`), so two seconds is two seconds at
  // any rate, and reading it next to this control implies it is a
  // consequence of it.
  videoFrameRate:
    t("settings.caption.frameRate", "How many frames per second the AI looks at in a video. Three per second is the default. At lower rates the AI loses animals between frames more often, so one animal gets split into several detections and verifying takes longer."),
  independenceInterval:
    t("settings.caption.independence", "Sequences of the same species at the same camera within this window are counted as one event. At 2 minutes or less, every sequence is its own event. The default is 30 minutes."),
  smoothing:
    t("settings.caption.smoothing", "Looks at all photos grouped into one sequence and changes an odd-one-out label to match the rest. Example: a burst that is mostly red deer with one stray roe deer gets the stray corrected to red deer."),
  taxonomicRollup:
    t("settings.caption.rollup", "When the model can't confidently name the exact species, it labels the animal with a broader group instead, such as genus or family. Example: unsure between two deer species, it labels the animal 'deer' rather than guessing one. On by default."),
  detectionImageSize:
    t("settings.caption.imageSize", "Images and video frames are resized to this size before detection. Larger can find small or distant animals but is slower and uses more memory. The model default is best in most cases."),
  imageAugmentation:
    t("settings.caption.augmentation", "A slower detection mode that can find a few more animals in difficult images or frames, but may add false positives. Off by default."),
  // One message, three times: the default fits every machine (it only looks
  // at GPU or no GPU, never at how strong the GPU is), and it is a power-user
  // knob (raising it does not make CPU inference faster, and too large a
  // value crashes a GPU run). Keep the three the same apart from the subject.
  detectionBatchSize: t(
    "settings.caption.detectionBatch",
    "How many images the detection model handles at once. The default is safe on any computer. A higher number can be faster on a strong GPU but needs more GPU memory. Leave it unless you know what you are doing.",
  ),
  classificationBatchSize: t(
    "settings.caption.classificationBatch",
    "How many crops the classification model handles at once. The default is safe on any computer. A higher number can be faster on a strong GPU but needs more GPU memory. Leave it unless you know what you are doing.",
  ),
  embeddingBatchSize: t(
    "settings.caption.embeddingBatch",
    "How many crops the embedding model handles at once. The default is safe on any computer. A higher number can be faster on a strong GPU but needs more GPU memory. Leave it unless you know what you are doing.",
  ),
} as const;

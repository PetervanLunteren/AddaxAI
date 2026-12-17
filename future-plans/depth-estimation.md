# Distance estimation in AddaxAI: design

Status: built, in the app since v7.25.0 (Dec 2026). Kept for the literature, our own test
and the reasons behind the choices. Where the code differs, the code is right.
Date: 2026-12-01. Replaces the investigation of 2026-09-17, which is in the git history.

The feature gives every animal box a distance from the camera in metres, so that users
can do camera trap distance sampling and related work without the manual ranging-pole
method. It follows the published method as closely as possible, so the app can cite it.

---

## 1. What changed since the first plan

The first plan proposed running the depth model once per deployment on an empty frame and
reading every animal's distance from that one map at the bottom of its box. That idea is
dropped.

- No paper or shipped tool does it. Every published pipeline runs the depth model on each
  animal image.
- Haucke et al. 2022 (section 3.2.1) say they tried sampling the reference image and got
  higher errors, because scenes change. They give no numbers.
- A spike on 14 public deployments showed the idea works on a steady camera, but it has
  no literature behind it.

The decision is to copy the published method. What stays from the first plan: reference
points per deployment, one distance column on detections, the Camtrap DP fields, projects
only, no model picker.

Two corrections to the first plan's reading list: Zampetti et al. 2024 does not use depth
estimation (distances were manual), and "Johanns et al." is the AUDIT paper.

---

## 2. The method

Haucke, Kühl, Hoyer and Steinhage 2022, as implemented in their own code
(https://github.com/timmh/distance-estimation, MIT).

1. **Reference frame.** One empty photo of the scene per deployment. The depth model runs
   on it and gives a raw relative depth picture.
2. **Reference points.** Spots at a known distance. A straight line is fitted from the
   raw depth value at each point to one over its distance (least squares). A point on
   another photo than the reference frame is first lined up with the reference, as in
   step 3.
3. **Each animal photo or video frame.** The depth model runs on it. Its raw depth is
   lined up with the raw depth of the reference frame by a robust straight-line fit
   (RANSAC) over the background: every pixel except those the reference puts at 25 m or
   more. The line from step 2 then gives metres.
4. **Reading the animal.** The 20th percentile of the depth inside the box. Values are
   kept between 1 and 25 m. Beyond 25 m the box gets no distance. The app stores such a
   box as 25 m, read as "25 m or more", so an empty value only means "not estimated"
   (phase 3). The box label shows it as "25+ m", the tables write 25.0, and the
   Camtrap DP radius stays empty (phase 4).

The model is DPT-Hybrid (MiDaS 3), the default in Haucke's code and the model in Haucke
2022, Henrich 2024 and McMurry 2026. Licence Apache-2.0, so commercial use is allowed.

### Why this model and not a newer one

The models that won the recent comparisons (Depth Anything V2 Large, UniDepthV2) are
non-commercial. The app already ships non-commercial classifiers with a licence link, but
that would lock out consultancies, who asked for this feature. DPT is the only free model
with peer-reviewed density results. Newer free models (Depth Anything 3 Small and Base,
MoGe-2) have not been tested on camera trap images in any paper.

### Options the papers offer that we do not take

- Piecewise calibration through the points. In our test it was better on one camera and
  worse on the other. The straight line from the paper stays.
- Blending toward the bottom of the box for animals beyond 10 m (Henrich 2024). It made no
  real difference in our test.
- The median inside a segmentation mask (Shahabaz 2026, TRAPPER). It needs a second heavy
  model, and no study compares it head to head with the percentile in the box.
- Leaving the animal boxes out of the line-up. The paper's text does, Haucke's code does
  not by default, because the robust fit ignores them anyway. Measured in phase 1: leaving
  them in was never more than 0.09 m worse, so we follow the code and the line-up does
  not depend on which boxes a photo has.
- Enlarging the depth picture to the photo's size before the line-up, as Haucke's code
  does. Measured in phase 1: working on the model's own 384 by 384 grid is as good or
  slightly better, and costs the same for an 8000 pixel still as for a small photo.

---

## 3. What the literature says

| Question | Finding |
|---|---|
| Per image or one map | Per image, in every pipeline and tool (Haucke 2022, AUDIT 2022, Henrich 2024, Raynes 2026, McMurry 2026, Shahabaz 2026, TRAPPER v2) |
| Relative or metric model | Relative plus calibration. Metric models without calibration are 30 to 70% off on wildlife scenes |
| Number of reference points | Stated minimum 2 (Haucke, Henrich) or 3 (Shahabaz, TRAPPER). Haucke: the more, the more robust. The TRAPPER docs advise 5 to 8 distances, for example 2, 5, 10, 15, 20 m. No study tests how many are enough |
| Reference object | A person or a 30 cm sign. Haucke also names trees, rocks and logs. Thin poles fail (source not found again on 2026-12-04, TRAPPER suggests a tripod with flagging tape) |
| Where the reference is marked | On the object itself: a mask (Haucke) or a box (TRAPPER), with the median depth inside. Nobody marks the ground |
| Accuracy | About 0.4 to 0.6 m within 10 m, 1 to 2 m from 10 to 20 m, 4 m or more beyond |
| Night | Only clearly worse for animals beyond flash range |
| Manual method | Two observers differ by 0.6 to 0.8 m. Manual against an instrument: RMSE 1.2 to 1.7 m |
| What distance sampling needs | 1 m bins at best, cut-off around 15 m. A camera that reads consistently too far or too near hurts density more than noise does |
| Quality control | A fit report per deployment that the user can reject (TRAPPER, camtrapDensity). One bad reference skewed whole cameras in three studies |

Other tools: TRAPPER v2 (alpha) is a port of Haucke's method. Agouti is fully manual, with
a pole at 25 or more positions and a person clicking the animal's foot. Zamba estimates
without calibration and publishes no accuracy. None of them does distance statistics in
the app. They export and leave the analysis to R.

Not read in full, because the publisher blocked access: Shahabaz 2026, Aamir 2025, Howe
2017, Leorna 2022. Their numbers here come from abstracts, code repositories and
secondary sources. Check them before citing a figure in the docs.

---

## 4. Our own test

Data: the Lindenthal camera traps dataset (a wildlife park, stereo ground truth at the
animal's feet), 9 reference points per camera, animals within 15 m.

First run, 2026-12-01, with Haucke's own code and his DPT-Hybrid weights file, 250 images
per camera and light condition. It showed the method reproduces the papers, and that
night animals work with a daylight reference:

| Camera and light | Reference | Animals | Mean error | Median error | Bias |
|---|---|---|---|---|---|
| B, day | day | 536 | 0.85 m | 0.76 m | +0.76 m |
| B, night | day | 325 | 0.96 m | 0.66 m | +0.59 m |
| B, night | night | 325 | 0.91 m | 0.60 m | +0.53 m |
| A, day | day | 1,242 | 1.64 m | 1.03 m | +1.03 m |

Regression figure, phase 1, 2026-12-01: our own code (`distance_script.py` through
`backend/scripts/check_distance_accuracy.py`), the model through `transformers`
(`Intel/dpt-hybrid-midas`), in env-pytorch on Apple MPS, 250 files per camera and light,
daylight reference. Compare with this after any change to the model or the maths.

| Camera and light | Animals | Mean error | Median error | Bias |
|---|---|---|---|---|
| B, day | 536 | 0.90 m | 0.81 m | +0.81 m |
| B, night | 325 | 0.86 m | 0.56 m | +0.54 m |
| A, day | 1,301 | 1.47 m | 0.92 m | +0.92 m |

By distance, B night: 0.44 m within 5 m, 1.01 m from 5 to 10 m, 1.10 m from 10 to 15 m.
A day from 10 to 15 m is 5.87 m off, on a camera whose far reference points are off by
3 to 4 m themselves.

- The numbers match the papers (about 1 m on zoo data in AUDIT, 1.85 m in the field in
  Haucke 2022), so the method is reproduced.
- Night animals work with a daylight reference. Users need no reference photos at night.
- It reads too far everywhere, by 0.5 to 1 m. The papers report the same direction. Part
  of it may be this dataset, where the measured distance is the ground at the feet.
- Beyond 15 m the error grows to several metres.
- Speed: 0.2 s per photo on the Mac's graphics chip (MPS), 0.7 s on its CPU.
- On the model's own grid our numpy line-up matches Haucke's scikit-learn path within
  0.04 m in every row.

Forest: four stills with tape-measured points (3 to 5 each) and one animal at a measured
distance in two of them. The leave-one-out error of those references is 2 to 10 m and the
two animals are 1.4 m and 4.3 m off. Too little to judge, but it says three points on tree
trunks make a weak reference. A forest video with 4 points had a leave-one-out error of
about 0.5 m and gave a distance for every analysed frame.

Limits: two camera positions in one park, greyscale, 848 by 480 pixels, looking down from
above. It is not a forest trail camera. No forest data with many measured animal
distances was available.

---

## 5. User experience

### 5.1 Names

| Thing | Name in the app |
|---|---|
| The value | Distance, shown as "12 m" |
| Section in the deployment sheet | Distance |
| The spots the user clicks | Reference points |
| The action | Estimate distances |
| Export column | `distance_m` |

The word "calibration" is not used for this feature. It already means the score threshold
page under Insights. The Detections viewer has a rarely shown row `Distance: 0.123`, the
distance to the cluster centre (`DetectionDetailModal.tsx:937`). It becomes "Distance to
centroid".

### 5.2 Where it lives

Projects only. Folder runs do not get it, and folder-run exports do not get the column.

On the Deployments page:

- A "Distance" column, always shown, with a status per deployment as plain text. A
  paired deployment shows a dash, because it cannot have points. Until 2026-12-07 the
  cell was a link to the reference dialog ("Set points" without points, the status
  otherwise). It was the only cell in the table that acted, and "Ready to estimate" as
  a link read as "click to estimate". Now cells show and the row menu, the selection
  bar and the sheet act: the row menu has "Reference points" and "Estimate distances".
- A checkbox per row, and one in the header that selects the rows the filter shows.
  While rows are selected, a bar above the table offers "Estimate distances (3)": it
  runs the selected deployments that have files to estimate, one after the other in one
  run, and skips the rest. The number says how many it will run, and with nothing to
  run the button is off and says why. The run clears the selection. A selection holds
  visible rows only: a row that a filter or a search hides leaves it and does not come
  back when the filter is cleared, as in Gmail and GitHub, so a run never takes a row
  the user cannot see. Until 2026-12-07 hidden rows stayed selected and were counted
  on the button.
- "Estimate distances" in the menu of each row, off when that deployment has nothing to
  estimate.

  Until 2026-12-04 this was one button in the page header that ran every deployment with
  work. It acted on rows the user could not see beforehand and ignored the filter, which
  was hard to explain. Select, then act is the usual pattern (NN/g on data tables, IBM
  Carbon's batch actions). The selection pieces are shared (`useBulkSelection`,
  `SelectAllCheckbox`, `TableSelectionBar`), ported from AddaxAI Connect, and are the
  ones issue #142 (bulk delete) asks for.
- In the deployment sheet a "Distance" section with the status, the fit figures, a button
  that opens the reference dialog and a button that runs this deployment.

Status of a deployment:

| Status | Meaning |
|---|---|
| Not set | No reference points yet |
| Ready to estimate | Reference points saved, and some files hold a box that counts without a distance: new points, new or moved boxes, a cancelled run, or a file a run could not read |
| Estimated | Every box that counts has a distance |

Until 2026-12-04 there was a fourth status, "12 files to estimate", for a deployment with
some distances. It was merged into "Ready to estimate": both ask for the same run, and the
run summary says how many files it did and which it could not read. The number of files
to estimate is still computed, in files rather than boxes, to decide which deployments
"Estimate distances" runs. A file that cannot be read keeps its deployment on "Ready to
estimate", and every run tries it again: right for a moved file, which is measured once it
is back, and accepted for a damaged one, which is rare.

### 5.3 One camera at one position

The reference only holds for one camera at one position. The app does not check this and
does not store points per camera folder. It asks, as the first step of the reference
dialog:

> Distance estimation only works when this deployment is one camera at one position. If
> it holds several cameras, or the camera was moved, the distances will be wrong. Split
> the deployment first.

With a link to split. The first design asked in a popup before the dialog, every time. A
popup shown that often is clicked away unread, so it became a step (2026-12-02).

### 5.4 The reference dialog

Four steps. A step bar across the top shows them, and every step can be clicked at any
time: the work goes back and forth, a weak fit sends the user back to the points. A step
that lacks something says what. A new reference opens on step 1, a saved one on step 4.

Every step has the same seven parts in the same places, so nothing moves between steps
(2026-12-03, after the published wizard guidance of Microsoft, NN/g, IBM Carbon and Apple,
and the app's own dialogs):

| Part | Holds |
|---|---|
| Header | "Reference points", the deployment's name, the step bar, close |
| Step heading | A title and one sentence, two short ones at most: people scan, the rest belongs in the docs |
| Media | Step 1 the sheet of pictures, the other steps one picture with arrows and a slider |
| Panel | Titled cards on the right, as in the Labels viewers: the state first, then what can be done. Also in step 1 (the deployment's folder, site, pictures, dates and period). On the picture steps the first card is the picture on screen, the same card as in the viewers |
| Message | One place under the cards, one message at a time: the most serious |
| Footer | Back on the left, the one main action on the right, with Enter, and an outline alternative next to it where a step has one. Step 1 is a question, so its two buttons are the answers: "Split this deployment" and "One camera, one position". Step 4 has "Save and next deployment" and "Save". The main button names its own action on every step ("Use this picture", "Check the points"), not "Next" |

A control that does not apply is disabled, not hidden, so the panel does not jump.
Closing asks first when the points or the reference image changed, and only then.
Removing the reference points is not in the dialog: it is in the deployment's info
sheet, behind a confirmation, because it also removes the distances.

A wizard that only goes forward was considered and not built, because of the going back
and forth. The first build (2026-12-02) had four steps with a large picture in every one;
the same day it became this, after a first try: a single picture does not answer step
1. A fifth step that only reviewed and saved was built and removed again: it repeated
what the Check step shows and cost a click on every deployment.

1. **Camera.** The question of 5.3, with 16 pictures spread over the time of the
   deployment, so a view that changes shows at a glance. Over time, not over the list: a
   day with 500 pictures must not fill the sheet. Where capture times cluster, the free
   places are filled from the rest of the list.
2. **Reference image.** The step opens on the saved reference image, or on the one the
   app proposes: an empty picture from around midday near the middle of the deployment.
   The picture on screen when the step is left, by any way out, becomes the reference
   image: there is no "use this picture" button, and no way back to the proposal, which
   is only a sensible start and no better than a person's pick (2026-12-03). The card
   describes the picture on screen. One switch, "Show only empties around midday",
   on by default: the same hours the proposal is taken from, because the app has no sun
   times and "daylight" would promise too much. A warning when the picture shows
   something, and another text when the deployment has no empty picture at all. Replacing
   a saved reference image is warned about on the last step, before Save, where it takes
   effect.
3. **Points.** Starts on the picture of the first point, or without points on the first
   picture of the deployment, with every picture to browse. Photos of a person with a sign
   at measured distances are taken when the camera is set up, so they are at the start;
   a point on any picture is lined up with the reference image, so natural objects can be
   clicked there too. Until 2026-12-04 the step started on the reference image, usually in
   the middle of the deployment, where the points rarely are. One click on
   the picture, then type the metres. Points may sit on several pictures, such as a
   person at 5 m and then at 10 m. Every point has a button that goes to its picture,
   always, also when it is the picture on screen: a button only some rows have reads as
   noise. A point can be removed. A fixed card "Tips"
   says before the first click what to aim for, from section 3: at least 3 points but
   more is better, aim for 5 to 8, spread from about 2 m to 20 m, and a click in the
   middle of the person, the sign or another solid object, not on thin poles or bushes,
   with the hint that scrolling zooms in.
   That last line is ours: a point reads a patch of 3 by 3 cells of the depth picture,
   where the papers read a mask or a box, so the click must land well inside something
   solid. Neither the number of points nor their spread gets a warning (both dropped
   on 2026-12-04): the card says them, a camera that sees no further than 12 m cannot
   do better, and too few points or too little spread shows in the average error.
4. **Check and save.** Check runs the model on the reference image and on every other
   picture with a point. It starts by itself whenever the step has no result for the
   points on screen: new points, and saved ones too, because their fit is stored but
   their layers are not. There is no Check button: one that is mostly disabled reads as
   an action that should do something (dropped on 2026-12-04). A Check that fails or is
   refused does not restart by itself; its error offers "Try again". The step shows the
   reference image only, with the browsing off, and its caption says so: the other
   pictures have no layers and no points there, and a point's row goes back to step 3,
   which is the one step that draws the points. It says what it does: loading the model, then "Checking
   picture 3 of 11". While it runs, one card with a spinner and that text covers the
   step's picture and cards, and the save buttons and the arrow keys are off: nothing
   of the step means anything before the Check is done. The card lies over the step
   rather than replacing it, so the picture stays loaded and shows with its layers at
   once. It refuses while another job runs. The fit report: the expected
   error on top, then one row per point in two columns under the headings Distance
   and Error: the typed metres and the point's leave-one-out error. An error is red
   only when it is large: more than 1 m and more than 30% of the point's own distance
   (`isLargeError`), because 2 m off at 18 m is this method on a far point and 2 m off
   at 3 m is a misplaced or mistyped point. Both figures are our judgment, not from the
   papers. Until 2026-12-07 the worst point was always red, also at +0.2 m, which read
   as a warning when nothing was wrong. The average error on top is the mean size of those errors, without their sign ("expected error" until 2026-12-04, stored as `expected_error_m`). The fitted distance of
   each point (`fitted_m`) is left out: it comes from the fit with all points, so next
   to the leave-one-out error it gave two numbers that did not add up (2026-12-04).
   Every point's number is the same circle as its marker on the picture, on steps 3
   and 4. The fit is judged here,
   so the save buttons are here. On the reference image two layers, together the depth
   map, with one switch "Show the depth map", on by default (two switches until
   2026-12-04: the caption names one depth map, and looking at the bare photo is the
   one thing to switch for). They are for the eye only: nothing is measured from them.
   - **Distance lines:** white lines from the points, every metre from 2 to 10 m and
     then 15, 20 and 25 m, every fifth metre thicker and labelled. They stop at 25 m,
     because the points cannot tell distances beyond that.
   - **Depth:** the model's own output as colours at half strength, red near and blue
     far, relative to this picture and without metres, with the sky left clear. It
     covers the whole scene, also where no distances exist, and does not depend on the
     points: it shows whether the model understands the scene.

   The first build coloured the depth by metres. That layer stopped abruptly at 25 m and
   left half an open landscape uncoloured, which read as "not estimated" (2026-12-02).
   Without the limit it reached only a little further, with numbers that mean nothing:
   the line from depth to one over the distance is fitted on points near the camera, and
   far away the model's values fall below what that line calls infinitely far.

- **Rules:** fewer than 3 points cannot be checked or saved. Step 3's main button is off
  until there are 3 points and every point has its metres, with the reason as its
  tooltip, and Enter and the step bar do not go past it either. So step 4 always has
  points to check, and no message tells an empty step what to add: the "Tips" card
  says it up front. From 3 it is allowed, and nothing warns about
  the points. Step 4 shows the average error, the mean size of the leave-one-out
  errors, and the error per point, red when it is large, and its caption says a large
  error can mean a mistyped or misplaced point. A warning above 2 m was dropped on
  2026-12-04: it repeated the caption and the table, the 2 m was our own choice and not
  a rule, and a high error is not always a mistake (guessed distances, a scene the
  model reads badly), so a yellow warning blamed the user. The dialog advises to click
  solid objects (the "Tips" card of 5.4).
- **Save** is only offered after a Check of exactly the points on screen, and stores the
  points with that fit. A paired deployment gets no dialog: it is two cameras.
- **Paired cameras never hold reference points or distances.** Two cameras are two
  views, and one reference image fits one. Saving points on a paired deployment is
  refused, and pairing a deployment that has points removes them and its distances;
  the Edit dialog says so before the save. Until 2026-12-07 the points stayed after
  pairing: the table showed a dash, the selection bar still offered a run, and the run
  failed.
- **Buttons:** "Save" and "Save and next deployment". Next is the next row of the
  Deployments table as it is sorted and filtered, skipping paired deployments. Estimating
  is not offered in the dialog: it is done on the Deployments page, for one deployment
  or for all, so points can be set for many deployments first.

### 5.5 Running

- The run uses the inference progress window itself, not a copy: same component, same
  phase rows, time remaining, Cancel. The rest of the app is blocked while it runs.
- It needs a model of about 490 MB. The first Check or run offers the download through
  the same step analysis shows when a model is missing. There is one fixed model, no
  picker, and it is not in the model list.
- Which boxes: every file that holds at least one box that counts (above the project's
  detection threshold, or verified), of any category. On such a file every box gets a
  distance, also the ones below the threshold, because they cost nothing extra.
- Videos: every analysed frame gets its distances. The card of a video animal shows the
  distance at the track's representative frame, the frame the card already shows.

### 5.6 One rule for what needs a run

A box without a distance still needs one. There is no list of pending work and no version
per box.

| What happened | How the distance becomes empty |
|---|---|
| A box was drawn by hand | A new box starts without a distance |
| A box was moved or resized | Its distance is cleared where the box is saved |
| The reference points changed | All distances of the deployment are cleared when the points are saved, and when they are removed. The reference dialog says so |
| The deployment was analysed again | Re-analysis deletes the deployment and makes a new one, so the boxes and the reference points are both gone. The overwrite dialog says so |
| The deployment was split | The new deployments start without reference points and without distances. The split dialog says so |

A run estimates the boxes that count and have no distance. Results are saved per batch of
files. Cancel stops the run and keeps what is done. The next run continues because those
boxes are still empty.

Saving points, removing them, starting an analysis and starting a run are refused while
any job runs. After a reload the run may go on before its window is back, and a change
of points then would mix old and new distances.

### 5.7 Where the result shows

- **Box label:** a third line under the species line, in whole metres ("12 m"), and
  "25+ m" at the far limit. The label code is shared, so it appears in every viewer, and
  the annotated image copies draw the same line. The Labels grid cards do not show it.
- **Exports:** `distance_m` with one decimal, as the last column of the Detections and
  Frames tables. In the Deployments table, also last, the number of reference points and
  the average error, so an analyst can drop badly referenced cameras. Camtrap DP:
  `individualPositionRadius` on the media-level rows.

There is no Distances page under Insights. Section 10.1 says why.

The angle to the animal (`individualPositionAngle`) is left out. It needs the camera's
field of view, which the app does not store.

---

## 6. Technical design

### 6.1 Model and environment

- The model runs in `env-pytorch`, loaded through `transformers` 4.49.0, which that
  environment already has. No environment file changes, so no rebuild for existing users.
- A user who only ran detectors does not have `env-pytorch`. The first use builds it,
  about 5 GB.
- The base environment was the other candidate. It has no `transformers` and no `timm`,
  so it would need a rebuild for everyone.
- The alignment step in Haucke's code uses scikit-learn, which is not in `env-pytorch`.
  Write it in numpy and test that it matches scikit-learn's `RANSACRegressor` on fixed
  data.
- Catalog: a fourth category `dep` in `models.json` with one model. The weights are
  mirrored to the Addax HuggingFace organisation. The category names are repeated in
  `manifest_manager.py`, `catalog_updater.py`, `model_storage.py`, `routers/ml_models.py`,
  `routers/projects.py` (readiness) and `frontend/src/api/types.ts`.

### 6.2 Storage

- `detections.distance_m`: nullable float. Video boxes have one row per analysed frame,
  so this covers videos.
- `deployments.distance_reference`: nullable JSON, in the pattern of `camera_offsets`. It
  holds the reference file, the points (file, x, y as fractions, metres), the fit report
  and what the current distances were estimated with.
- No new table, so project packages, deployment purge and split need no table changes.
- One migration. Both columns are nullable and no rows are touched.
- The distance reaches the viewers through the two detection responses in the backend
  (`schemas/detection.py`, `schemas/file.py`) and one type in
  `frontend/src/api/types.ts`. The grid payload (`schemas/label.py`) does not carry it,
  because the cards do not show it.

### 6.3 Backend

| Piece | What it does |
|---|---|
| `ml/inference/distance.py` | The maths only: the fit, the alignment, reading a box, the leave-one-out figure. No model needed. It sits next to the script, which can only import its siblings |
| `ml/inference/distance_script.py` | Runs in the model environment. Loads the model, walks the files, writes results per batch. Video frames come from `video_iter.iter_wanted_frames`, the helper video classification uses |
| `ml/inference/distance_model.py` | Starts the script, in the shape of `embedding_model.py`: `clean_python_env`, `popen_group`, `track_subprocess`, progress from tqdm lines |
| `workers/distance_worker.py` | The job. Progress, cancel, saving per batch. Cancel handling follows `detection_worker.py`, because the re-embed job cannot be cancelled |
| Routes under deployments | Read and save the reference, Check, Estimate for one deployment or for all that are out of date |

- A new job type, in both `models/job.py` and `api/schemas/job.py`.
- The Estimate and Check routes refuse with a 409 when `has_active_jobs` is true. Today
  only package import does that and the blocking window is the only other guard.
- Database and file work in the worker goes off the event loop with its own session
  (DEVELOPERS.md, "Endpoints and the event loop").
- The box update path clears `distance_m` when the box coordinates change.

### 6.4 Front end

| Piece | What changes |
|---|---|
| Progress | `RunQueueModal` and `AnalysisProgress` get a Distance phase. `useTaskProgress` has a closed list of phase names. Re-attach after a reload on the Deployments page, by job type |
| Reference dialog | New, on `AnnotationCanvas` in read-only mode with a point layer. `getStagePointerPos` already turns a click into image coordinates. Its steps are drawn by the folder run's step bar, made shared (`ui/step-bar.tsx`) |
| Picture list | The deployment's pictures in time order, each with whether it is empty (`File.observation_type`) |
| Box label | A third line in `computePillLayout` (`lib/detection-overlay.ts`), which feeds both the canvas label and the SVG label |
| Deployments page | The column that opens the dialog, the sheet section, the row selection with its bar, the row menu action |

### 6.5 Exports

- Headers in `crud/export.py`: `_DISTANCE_HEADERS` after the bbox columns of
  Detections and Frames, two columns at the end of `_DEPLOYMENTS_HEADERS`, and the radius
  on the per-box media rows of Camtrap DP. The blank and event rows have no box.
- Folder runs: the column is in `OMITTED_COLUMNS` in
  `ml/postprocessing_outputs/_table_columns.py`.
- All new columns are appended, so no existing column moves. The release note names the
  new columns. The golden files in `tests/data/export_golden/` changed.

---

## 7. Phases

Everything is built on the branch `distance-estimation` and merged into `main` when
phase 6 is done. From phase 2 on the feature is visible in the app but not finished, so
it must not reach a release before that.

Every phase ends with something that can be tried by hand, and carries its own tests from
section 8. Every phase starts in plan mode, with the prompt in 7.1. Phase 5 is the
exception: it is a discussion in the terminal.

### Phase 1: the method

Built: `ml/inference/distance.py` (the fit, the alignment in numpy, reading a box, the
leave-one-out figure) and `ml/inference/distance_script.py`, run from the command line.
Nothing in the app changes.

Status: done on 2026-12-01. The regression figure is in section 4. The device pick of
the torch scripts is shared in `ml/inference/torch_device.py`, checked end to end with an
analysis of photos and a video with a classifier and embeddings.

Done when:

- The script runs on the Lindenthal data with the `transformers` loader and gives the
  numbers of section 4, within a few centimetres. Those numbers are noted as the
  regression figure.
- The numpy alignment matches scikit-learn's `RANSACRegressor` on fixed data.
- A video is read through `video_iter` and gives a distance per analysed frame.
- The unit tests of `ml/inference/distance.py` pass.

### Phase 2: reference points

Built: the `dep` model category and the download on first use, the migration with both
columns, the routes to read and save the reference and to Check, the confirm popup, the
reference dialog with the fit report, and the "Distance" section in the deployment sheet
that opens it.

Done when:

- On a deployment the user can confirm the popup, see the proposed reference frame, step
  through the photos with the quick filters, click points, type metres and save.
- Check shows the error per point, the leave-one-out figure, the distance lines and the
  depth picture.
- The point rules hold: fewer than 3 points cannot go on, and a warning shows until
  there are 5 points with enough spread (both dropped in phase 5, see 5.4).
- Check refuses while another job runs, and offers the model download when it is missing.

Status: done on 2026-12-01. Tested in the browser on a throwaway data folder. The model
is mirrored unchanged at `Addax-Data-Science/DPT-HYBRID-MIDAS` and downloads through the
app's own path.

Settled at the start of the phase (2026-12-01):

- Point rules: the minimum stays 3. A warning fires when the average error is above
  2 m, next to the count and spread warnings (all three dropped in phase 5), and the dialog advises points on
  solid objects (first "on the ground", corrected on 2026-12-04: the papers mark the
  object itself). The forest stills of phase 1 (3 to 5 points on trunks, 2 to 10 m off) are
  what the error warning catches. No point count is tested in the literature.
- Check returns two pictures of the reference frame from the script: the depth as
  colours and the lines at 5, 10 and 15 m. They are not stored.
- Photos and video frames can both hold points and be the reference frame.
- The proposed reference frame: the empty file taken between 10:00 and 14:00 closest to
  the middle of the deployment, else the empty file closest to the middle, else the
  file closest to the middle. No sun times, so no site or timezone is needed.
- "With people" is a file with a person box that counts (threshold or verified), not
  the file's own category, which names only the strongest box.

For phase 3, to check first: an analysis may create a new deployment row, in which case
"analysed again, the reference points stay" (5.6) does not hold as written. Checked in
phase 3: it does create a new row, and 5.6 now says the points are lost.

### Phase 3: the run

Built: the worker and its job type, the inference progress window with a Distance phase,
cancel, the routes to estimate one deployment and all that are out of date, the status
column, the page action, and the one rule of 5.6 (the box update path clears the
distance, changed points clear all).

Done when:

- One deployment and all deployments can be estimated, with the same window as an
  analysis run, time remaining included.
- Cancel keeps what is done, and the next run does only the rest.
- A hand-drawn box, a moved box, a lowered threshold and changed points each turn the
  status to "out of date" with the right number.
- A split leaves the new deployments without points and distances, and the split dialog
  says so.
- A second job cannot be started while one runs, also after a page reload.

Status: done on 2026-12-01. Tested in the browser on a throwaway data folder: a run of
all deployments, Save and estimate, a cancel that kept 43 of 129 files and a rerun that
did the other 86, the window coming back on the Labels page after a reload, 409s on an
analysis start and on removing points during a run, the status after a drawn box, a
moved box, a lowered threshold and changed points, and an analysis run and cancel in the
shared window. The split is covered by the backend tests only, because the test data has
no subfolders.

### Phase 4: the result

Built: the third line of the box label, also in the annotated image copies,
`distance_m` in the Detections and Frames exports, the two quality columns in the
Deployments export, the Camtrap DP radius, the folder-run omission, and the rename of the
old viewer row to "Distance to centroid".

Done when:

- "12 m" shows on the box in every viewer, for photos and for video cards.
- The exports carry the new columns, the golden files are updated, and folder-run exports
  are unchanged.
- The release note names the new export columns.

Status: done on 2026-12-02. Settled at the start of the phase: the new columns go last,
so nothing shifts; a box at the limit reads "25+ m" on the label and 25.0 in the tables;
the grid cards do not show the distance; the annotated copies do, with no switch; the
Deployments columns are `distance_reference_points` and `distance_average_error_m`.
The label layout now returns its lines as a list, so every renderer draws what it gets
instead of one branch per line.

Tested in the browser on a throwaway data folder with the test set in
`~/Downloads/example-data/distance-test-data` (Lindenthal camera B, Haucke's demo transect, one forest
video of Shahabaz): the line on photos, on a video card, per frame while a video plays,
in the detection viewer and on the weak boxes shown with I, "25+ m" on a far box, a
moved box losing its line at once, the tables, Camtrap DP and an annotated copy. The
folder-run omission and the video track radius are covered by the golden files only. Two
Lindenthal photos read 1 and 2 m too far against the stereo distance, the known bias.

### Phase 5: Peter's test and the fixes

Peter tests the feature end to end himself, with the test set in
`~/Downloads/example-data/distance-test-data`, and gives his feedback in the terminal. Every fix is
discussed first and then built with its tests. No checklist and no feedback file.

Done when:

- Peter has no open points left.
- The backend tests and ruff pass, and the front end lint, typecheck and tests.

### Phase 6: docs and merge

Built: the user docs with the field protocol (section 9, through `/docs-partner`), the
new columns in `docs/docs/reference/exports.md`, the final DEVELOPERS.md section, and
TODO.md brought up to date. Its density item was rewritten on 2026-12-04 into
"DISTANCE SAMPLING HAND-OFF, ONLY WHEN ASKED" (section 10.1).

Checked on 2026-12-04: the tables give an analyst what distance sampling needs. Section
10.1 lists the columns, and what the docs must warn about.

Done when:

- The docs site builds without broken links.
- The branch is merged into `main`.

### 7.1 The prompt that starts every phase

```
## plan

Instructions:
* Switch to plan mode, I want this task to be done with "plan mode on"
* Codex will review your output once you are done, so make sure you exceed his expectations
* do not sugar coat, be honest and clear
* Read all MD file in root to get a understanding of the project.
* If something is unclear at any point, stop and ask before continuing.
* Prioritize simplicity and clarity over perfection. The code must be clean, easy to read, and understandable for collaborators. Avoid unnecessary complexity.
* I'm not in a rush. Please be precise and do the task thoroughly.
* Follow the KISS principle (Keep It Simple Stupid). Keep things as simple as possible.
* Follow the DRY principle (Don't Repeat Yourself). Avoid duplication and maintain a single source of truth.
* Follow the YAGNI principle (You Aren't Gonna Need It). Do not build functionality until it is actually needed.
* Before changing code, explain the current architecture and the intended change in your own words.
* Make the smallest safe change that solves the problem.
* Prefer simple, boring, maintainable code over clever abstractions.
* You can do web queries if you wish.
* A minimalist set that caters for all is a good design.
* Do not introduce new dependencies unless there is a clear benefit.
* Preserve existing behaviour unless explicitly asked to change it.
* Update or add tests for the changed behaviour.
* Please do webqueries if you wish to clarify things. I'm not in a rush and have enough tokens.
* I do not want complex heuristics designed to handle every possible edge case. Prefer a simple, consistent rule that works well across all situations.
* Run the relevant checks, tests, linters, and type checks before finishing (backend only).
* Document any important trade-offs, risks, or follow-up work.
* If you find unrelated issues, mention them separately, but do not fix them unless asked.
* Use a clear mental model that makes the feature easy for users to understand. Good UX should feel simple.
* make sure you test it properly and only stop when everything passes. I want you to test it e2e. You have the crome claude extention.
* Please ask me any question for clarification. I would rather that you ask too many questions than assume certain details.
* KISS, DRY, YAGNI. Be critical and honest. Prefer simple, robust, maintainable solutions. Be thorough and don't cut corners. A minimal set that caters for all is good design. Separate concerns. Research established solutions and industry best practices when needed. Learn from proven implementations. Don't reinvent the wheel. Apply programming principles pragmatically, not dogmatically. Consult the following reference when making non-trivial design or architectural decisions:
https://raw.githubusercontent.com/webpro/programming-principles/refs/heads/main/README.md Before finalising, critically review your implementation against these principles. Identify and resolve unnecessary complexity, duplication, premature abstractions and poor separation of concerns.
* at the top of the plan file show a ballpark figure of the proposed (estimated) Line changes (separated by code/comments/docs/tests), the net line changes (+ / - (net)) and the number of files.
* At the top of the plan file below the ballpark figure, it should have a plain English summary of maximum a few sentences with n easy to follow plain English words and sentences that describes the problem and how to solve it.
* Ask me clarifying questions before beginning. Based on the conventions set out in the MD files in root and your knowledge, give your recommended solution to each questions you ask me. The minimum number of questions (in interactive mode with selectable predefined multiple choice answers, the first always being your recommended answer) to ask me is 4
```

The task that follows the prompt is the phase: its "Built" and "Done when" lists above,
with sections 2, 5 and 6 of this file as the design it has to follow.

## 8. Tests

- `ml/inference/distance.py`: the fit, the alignment on made-up data with known scale and shift,
  reading a box, the leave-one-out figure, the numpy alignment against scikit-learn.
- The worker with a fake model: progress, cancel keeps what is done, a rerun fills only
  the empty boxes, changed points clear everything first.
- Routes: saving and reading the reference, the point rules, the 409 guard.
- The box update path clears the distance.
- Migration: the chain from base matches the models.
- Exports: the new columns, the golden files, the folder-run omission.
- Front end: the label layout with a third line.

## 9. Docs

- A page under `docs/docs/understanding/` on what the distance is, how good it is and
  where it stops (15 m, the reads-too-far bias, one camera at one position).
- A field protocol: a person or a sign at 5 to 8 measured distances from 2 to 20 m, one
  photo each, with the camera in its final position.
- What the distance is for, and that a density estimate is done outside the app.
- A short section "Distance sampling in R": which tables and columns to use, and the four
  warnings of section 10.1.
- `docs/docs/reference/exports.md`: the new columns.
- DEVELOPERS.md: a section on the method and the one rule in 5.6.

## 10. Known limits and open points

- The first use builds a 5 GB environment for users who only ran detectors.
- A run takes about a second per file on a laptop without a GPU.
- The method reads 0.5 to 1 m too far in our test. The docs must say so, because a camera
  that reads consistently too far lowers a density estimate.
- No test on forest trail cameras with measured animal distances. A request for such data
  to the authors of Shahabaz et al. 2026 is unanswered.
- A camera that moved halfway through a deployment gives wrong distances without a sign.
  Splitting is the remedy.
- Every file is measured against the reference image on the model's square grid, so it
  must show the same view. A file whose width over height differs from the reference
  image's (more than 1%) is never a file to estimate: no run takes it, it keeps no
  distance, and it does not hold the deployment on "Ready to estimate". The deployment
  sheet says how many such files there are ("No distance: 12 files are not the shape of
  the reference image"). A camera that takes a 4:3 photo and a 16:9 video per trigger
  therefore gets distances for one of the two only: the kind the reference image is. A
  test gave the other kind distances 15% off without any sign. The rule is one function,
  `distance.same_shape`, asked in SQL from the sizes the database holds
  (`crud/distance_estimate._same_shape`) and by the script on the picture itself, for a
  point picture and for a file of unknown size. A video of the same shape with a
  narrower view cannot be told apart and is still measured. Until the Windows test of
  2026-12-07 the script alone skipped such files, so every run tried them again.
- The script writes the two pictures of a Check with `cv2.imencode` and a plain file
  write, not `cv2.imwrite`: on Windows that cannot open a path with a character outside
  the system code page, such as the temp folder of a user called José, and fails
  without a word. `cv2.imread` has the same flaw and is not used anywhere.
- The app gives no density estimate (animals per square kilometre) and no ready-made
  file for it. Section 10.1 says why.
- There is no Distances page. The first design had one: a histogram per species of the
  distance at first detection, one count per independent event. Dropped on 2026-12-02,
  because the rules it needed (which box when there are several, what to do with an event
  without a distance) had nothing behind them. The reason given then, that such a
  histogram is the input of no method, was too strong: it is not the input of distance
  sampling, which uses every animal at snapshot moments, but it is the input of the
  effective detection distance and of the detection zone. The page was looked at again on
  2026-12-04 and dropped together with the export of section 10.1.

### 10.1 What we do not build, and why

Decided on 2026-12-04, after a literature study, a look at how other tools do it and a
plan that was stopped halfway. Pick this up only when a user asks, and start from what
they want to see.

- **Setting points and running stay on the Deployments page.** TRAPPER v2 works the same
  way: calibration belongs to the deployment and the run is an action on the deployments
  list. No tool gives distance its own menu entry. A page shaped like Process would be a
  second deployments table for a feature few people use: about 5% of camera trap studies
  use any density method for unmarked animals.
- **No density estimate.** Analysis choices move the result by a factor of 2 to 5: the
  left truncation (23 or 113 hedgehogs per square kilometre with a cut-off 1 m apart,
  Mason et al. 2022), animals reacting to the camera (0.75 against 0.26 per square
  kilometre for a duiker), and the interval for photo cameras. The makers of the method
  say to choose the model by hand. No tool goes from images to a density in a GUI: Agouti
  and TRAPPER stop at a number per animal, Distance for Windows starts from distances.
- **No ready-made file for the R package Distance.** Planning it showed that a "ready"
  file needs rules that are the analyst's to make:
  - Photos are not videos. For videos an observation is every animal at fixed moments,
    usually 2 s apart. For photo cameras it is the first photo of each trigger, and the
    effort needs the mean time between triggers, estimated from the data per camera type
    (8 to 15 s where the manual said 2 s). A wrong value gave densities 18 to 53% too
    low, and thinning photos to a fixed grid 87 to 96% too low (Kühl et al. 2023).
  - A camera that takes a photo and a video per trigger shows the same visit twice.
  - What a sample is (a deployment or a location), how long a camera worked, and which
    half-estimated cameras count.
- **No Insights page.** Without the file it has no job, the status per deployment is
  already on the Deployments page, and nobody asked for it.
- **No body size, box area or speed.** All three need the field of view. A distance
  error of 0.5 to 1 m is 5 to 20% of a body size, where sexes differ by about 8%.
  Animals travel at 0.1 to 0.3 m/s, so 1 m of depth noise between frames inflates a speed
  several times. A box area in square metres has no use in the literature.

What an analyst uses today:

| Need | Where it is |
|---|---|
| Distance per animal on photos | `distance_m` in the Detections table, with the capture time |
| Distance per animal per analysed video frame | `distance_m` in the Frames table, with `frame_offset_seconds` and `track_id` |
| Effort per camera | `trap_nights` in the Deployments table |
| How good a camera's reference is | `distance_reference_points` and `distance_average_error_m` in the Deployments table |
| Times for the activity pattern | The Counts table: one row per sequence and species, with its start time |
| Camtrap DP | `individualPositionRadius` |

Four warnings for the docs section "Distance sampling in R":

1. Photo cameras need the mean time between triggers, not a fixed 2 s (Kühl et al. 2023).
2. The field of view is not in the tables. In R it is `sample_fraction = angle / 360`,
   and it must not also be put into the effort.
3. A camera without detections of a species still needs a row with its effort and an
   empty distance, or its effort is lost when the data are cut down to one species.
4. A distance of 25.0 means "25 m or more". Truncate below it, as the papers do at 10 to
   15 m.

Not read in full: Howe et al. 2017 and Aamir et al. 2025 (blocked). The speed figures
are a simulation, not a measurement.

## 11. Sources

- Haucke, Kühl, Hoyer, Steinhage 2022, Overcoming the distance estimation bottleneck in
  estimating animal abundance with camera traps, Ecological Informatics.
  https://arxiv.org/abs/2105.04244
- Johanns, Haucke, Steinhage 2022, Automated distance estimation for wildlife camera
  trapping (AUDIT), Ecological Informatics. https://arxiv.org/abs/2202.04613
- Code of both: https://github.com/timmh/distance-estimation
- Henrich et al. 2024, A semi-automated camera trap distance sampling approach for
  population density estimation, Remote Sensing in Ecology and Conservation.
  https://zslpublications.onlinelibrary.wiley.com/doi/10.1002/rse2.362
- Shahabaz et al. 2026, From relative to metric, Ecological Informatics 96, 103846.
  https://doi.org/10.1016/j.ecoinf.2026.103846 and
  https://github.com/ahmedshahabaz/distance_sampling
- Aamir, Wijers, Loveridge, Markham 2025, A robust metric distance and height estimation
  pipeline for wildlife camera trap imagery, Ecological Informatics.
  https://www.sciencedirect.com/science/article/pii/S1574954125005291
- Niccoli et al. 2025, Benchmark on monocular metric depth estimation in wildlife
  setting. https://arxiv.org/abs/2510.04723
- Raynes et al. 2026, Deep in the jungle (preprint). https://arxiv.org/abs/2601.22917
- McMurry et al. 2026 (preprint).
  https://www.biorxiv.org/content/10.64898/2026.06.14.732225v1
- Howe, Buckland, Després-Einspenner, Kühl 2017, Distance sampling with camera traps,
  Methods in Ecology and Evolution.
  https://besjournals.onlinelibrary.wiley.com/doi/full/10.1111/2041-210x.12790
- Kühl, Buckland, Henrich, Howe, Heurich 2023, on the snapshot interval for cameras that
  take photos, Ecology and Evolution 13, e10599.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC10571013/
- Howe, Buckland, Després-Einspenner, Kühl 2019, Model selection with overdispersed
  distance sampling data, Methods in Ecology and Evolution.
  https://research-repository.st-andrews.ac.uk/handle/10023/18520
- The camera trap vignette of the R package Distance.
  https://distancesampling.org/Distance/articles/web-only/CTDS/camera-distill.html
- Mason et al. 2022, on left truncation in camera trap distance sampling.
  https://doi.org/10.1002/rse2.272
- Rowcliffe et al. 2016, Wildlife speed cameras. https://doi.org/10.1002/rse2.17
- Hofmeester et al. 2017, on the effective detection distance.
  https://doi.org/10.1002/rse2.25
- Agouti, density estimation. https://docs.agouti.eu/using/density_estimation.html
- TRAPPER distance estimation.
  https://trapper-project.readthedocs.io/en/v2/how-to/ai-pipeline/distance-estimation/
- Lindenthal camera traps. https://lila.science/datasets/lindenthal-camera-traps/
- Camtrap DP observations schema.
  https://raw.githubusercontent.com/tdwg/camtrap-dp/main/observations-table-schema.json

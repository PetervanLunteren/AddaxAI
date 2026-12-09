---
sidebar_position: 1
title: Exports
---

# Exports

What is in the files AddaxAI writes. Most of this page covers the columns in the CSV and XLSX tables, which hold the same columns either way; XLSX just puts each table on its own sheet. The recognition file is described at the end.

In a project, every export on the Export page works the same way: press Export, choose which deployments, pick the variant, pick a folder, Start. The files are written into that folder and the last screen opens it. An export never replaces a file that is already there: a second spreadsheet of the same project on the same day is saved with `_2` in the name. The recognition file is the one exception, it goes into each deployment folder and replaces the previous one, because that is where Timelapse looks.

Files are named after what they hold, the project and the date, for example `spreadsheet-kenya-2026-10-14.xlsx`. The spreadsheet is either one XLSX workbook with the five tables as sheets, or the same five tables as CSV or TSV files (`summary-…`, `counts-…`, `detections-…`, `files-…`, `deployments-…`).

One limit to know if your project is large: an Excel sheet holds at most 1,048,576 rows, so a table bigger than that cannot be saved as XLSX. AddaxAI tells you when this happens instead of writing a file Excel cannot open. Pick CSV for those projects, it has no row limit.

In CSV and TSV files, a text value that starts with `=`, `+`, `-`, `@`, a tab or a carriage return gets a `'` in front, for example `'=1+2`, so Excel opens it as text instead of running it as a formula. Numbers are written as they are. The XLSX workbook stores such values as text without the `'`, and the Camtrap DP files keep every value unchanged.

AddaxAI exports six tables. Which one you want depends on the question you are asking. A folder run has no [sites and no deployments](../understanding/how-a-project-is-organised.mdx), so the Deployments table is projects only.

| Table | One row is | Use it for | Available in |
|---|---|---|---|
| Summary | one species | a quick overview of what was found and how much | Both |
| Counts | one species in one sequence | ecological analysis. Start here | Both |
| Detections | one box on a photo, or one animal in a video | model checking, bounding boxes, time on screen | Both |
| Frames | one box on one video frame | movement, per frame analysis | Both, when ticked |
| Files | one photo or video | one label per file, file lists, finding blanks | Both |
| Deployments | one camera period | effort, trap nights, locations | Projects |

## What the tables contain

The tables hold the same set of detections, and it is the same set the app shows you. Three rules decide it, and they work the same way in a project and in a folder run.

Anything below your [counting threshold](../understanding/confidence-and-verification.md) is left out, unless you verified it yourself. A detection you verified always stays in, whatever it scored, because your decision outranks the score.

For videos, the Detections table is the Labels page as a table: one row per card, so one row per animal the AI followed, with its box on the frame where the AI saw it best and the frames it was on screen. Its other boxes are in the Frames table.

Species you left out of the project's species selection are left out of the tables too, unless you verified them. A photo that only shows such a species still has its row in the Files table, without a species.

The recognition file described at the end of this page is complete on purpose: it also holds the boxes below your counting threshold.

## Every row says where it came from

Counts, Detections and Files repeat the site, the camera period and the sequence on every row, in the same columns and the same order: `site_name`, `latitude`, `longitude`, `site_tags`, then `deployment_id`, `deployment_start`, `deployment_end`, `deployment_tags`, then `sequence_id`, `sequence_start`, `sequence_end`. Detections also carries its file: `file_id`, `relative_path`, `datetime`, `image_width`, `image_height`. So you can filter one table on a site, a tag or a date in Excel without looking anything up in another table. The ids are still there if you prefer to join.

Detections and Files are in capture order. Photos taken in the same second follow their file names, which is the order the camera took them in, and photos without a capture time come last. Boxes on one photo or video frame are listed strongest first. The recognition file uses the same order.

## Summary

One row per species, plus one row each for people, vehicles and animals without a species. The first sheet of the workbook, so you see what was found before anything else. Each count column counts one of the other tables, so the numbers can always be traced back.

| Column | Meaning |
|---|---|
| `detection_category` | animal, person or vehicle |
| `classification_label` | The species label as used by the model. Empty for people, vehicles and animals without a species. A box whose label is just `animal` counts as an animal without a species |
| `taxon_class` to `taxon_variant` | Taxonomy, broad to specific |
| `scientific_name` | Scientific name. Reads `Person`, `Vehicle` or `Animal` when there is no species |
| `common_name` | Common name, with the same fallback |
| `n_images` | Photos with at least one box of this species |
| `n_videos` | Videos with at least one box of this species |
| `n_detections` | Boxes of this species, the rows in the Detections table |
| `n_events` | [Events](../understanding/detections-events-observations.mdx#event) of this species, the number the app shows |
| `n_individuals` | Animals of this species, counted once per event: your confirmed numbers where you set them, otherwise the AI's. The number the app shows |

A row exists when the species has at least one box in the Detections table. A species you added by hand on the Counts page, without a box, has no row here. Boxes you marked as false are not counted either, although they stay in the Detections table as a record.

## Counts

One row per species per [sequence](../understanding/detections-events-observations.mdx#sequence), with the count, so an animal is counted once per sequence instead of once per photo. An animal that stays around has a row in every sequence it is in. So the total of the `count` column can be higher than the number in the app and in the Summary table, which count it once per event. If you split a species into groups on the Counts page (adult and juvenile, male and female), each group is its own row. This is the analysis-ready table.

| Column | Meaning |
|---|---|
| `sequence_id` | Identifier of the sequence |
| `site_name`, `latitude`, `longitude`, `site_tags` | The site, as in the Deployments table |
| `deployment_id`, `deployment_start`, `deployment_end`, `deployment_tags` | The camera period, as in the Deployments table |
| `trap_nights` | How long that camera was out, as in the Deployments table, so count per trap night is one formula on the row |
| `sequence_start` | Time of the first photo in the sequence, camera local time |
| `sequence_end` | Time of the last photo in the sequence, or the end of its last video |
| `category` | animal, person or vehicle |
| `classification_label` | The species label as used by the model |
| `taxon_class` | Class, for example mammalia |
| `taxon_order` | Order, for example carnivora |
| `taxon_family` | Family, for example canidae |
| `taxon_genus` | Genus, for example vulpes |
| `taxon_species` | Species |
| `taxon_variant` | One level below species, when the model predicts it, for example adult or juvenile. Empty for most models |
| `scientific_name` | Scientific name, written in full |
| `common_name` | Common name for display |
| `count` | Number of individuals. Your confirmed number if you set one, otherwise the AI's highest number seen in a single photo or video frame |
| `ai_count` | The AI's number: the highest count seen in a single photo or video frame of the sequence |
| `human_count` | The number you set on the Counts page. Empty if you did not set one |
| `max_n_file_id` | The photo or video the AI's count was made on. Empty for a row you added by hand |
| `max_n_frame` | For a video, the frame the AI's count was made on. Empty for a photo and for a row you added by hand |
| `max_n_offset_seconds` | For a video, how many seconds into the video that frame is. Empty for a photo and for a row you added by hand |
| `max_n_time` | The camera-local time of that frame or photo. Empty for a row you added by hand |
| `first_arrival_time` | When the species was first seen in the sequence, camera-local time. Empty when the files carry no capture time |
| `sex` | female or male, if you set it. Empty means unknown |
| `life_stage` | adult, subadult or juvenile, if you set it |
| `behavior` | What the animals were doing, if you set it, for example foraging |
| `sequence_notes` | Your note on the sequence, repeated on each of its rows |
| `is_confirmed` | TRUE if you confirmed the count for this sequence |

## Detections

One row per card on the Labels page, including the ones you marked false and the ones the species model called blank. For a photo that is one box; for a video it is one animal the AI followed. Use it when you care about individual boxes or animals. A file without a card does not appear here.

| Column | Meaning |
|---|---|
| `detection_id` | Identifier of the box |
| `site_name`, `latitude`, `longitude`, `site_tags` | The site, as in the Deployments table |
| `deployment_id`, `deployment_start`, `deployment_end`, `deployment_tags` | The camera period, as in the Deployments table |
| `sequence_id`, `sequence_start`, `sequence_end` | Which sequence, and when. Empty if not grouped |
| `file_id` | Which file it is on |
| `relative_path` | Path inside the deployment folder. The full path is in the Files table |
| `datetime` | Capture time of the file, camera local time |
| `image_width`, `image_height` | Size of the image in pixels. Empty when the size was not recorded |
| `detection_category` | animal, person or vehicle |
| `detection_confidence` | How sure the detector was there is something there |
| `classification_label` | The current species label. May be your correction |
| `classification_confidence` | Score for the current label. Always 1.0 when a human set it |
| `ai_classification_label` | The label the app showed before you touched it, kept even after you relabel |
| `ai_classification_confidence` | Score for that label |
| `classification_method` | machine or human, who set the current label |
| `is_verified` | TRUE if you verified this detection |
| `taxon_class` to `taxon_variant` | Taxonomy, broad to specific. `taxon_variant` sits below species (adult, juvenile) and is empty for most models |
| `scientific_name` | Scientific name |
| `common_name` | Common name |
| `frame_number` | Frame index for videos, empty for photos |
| `track_id` | Which animal in the video the box belongs to, the tracker's own number within that video. Empty for photos |
| `track_start_frame`, `track_end_frame` | First and last checked frame the animal was on |
| `track_frame_count` | How many checked frames hold a box of it, which is its number of rows in the Frames table |
| `track_start_time`, `track_end_time` | The camera-local times of those two frames |
| `track_duration_seconds` | Seconds from the first to the last of those frames. An animal seen on one frame reads 0. Empty when the video has no known frame rate |
| `bbox_x`, `bbox_y` | Top left corner of the box, 0 to 1 |
| `bbox_width`, `bbox_height` | Size of the box, 0 to 1 |
| `distance_m` | Estimated distance from the camera to the animal, in metres. 25.0 means 25 m or more. Empty when not estimated. See [estimate distances](../guides/estimate-distances.mdx) |

The `track_` columns are empty for photos.

Box positions are fractions of the image, not pixels. Multiply by `image_width` and `image_height` on the same row to get pixels.

To see where the AI was wrong, compare `ai_classification_label` with `classification_label` on rows where `is_verified` is TRUE.

One thing to know before you read too much into that. `ai_classification_label` is the label after cleanup, the one the app put in front of you, not the model's raw output. That raw call stays in the `results.json` on disk. So the comparison scores the whole pipeline, model plus rollup plus smoothing. See [how labels get cleaned up](../understanding/label-cleanup.md).

## Frames

Every box of every animal in the Detections table, one row per checked video frame. It is by far the largest table, so it is only written when you tick 'Include the frames table' next to the format. Same columns as the Detections table, without the `track_` span columns and with:

| Column | Meaning |
|---|---|
| `frame_time`, `frame_offset_seconds` | When the frame is: camera-local time, and seconds into the video |
| `is_representative` | TRUE on the box that stands for the animal, the one its Detections row shows |

Group by `file_id` and `track_id` to follow one animal through a video. `distance_m` is the distance on that frame.

## Files

One row per photo or video, whether or not anything was found.

| Column | Meaning |
|---|---|
| `file_id` | Identifier of the file |
| `site_name`, `latitude`, `longitude`, `site_tags` | The site, as in the Deployments table |
| `deployment_id`, `deployment_start`, `deployment_end`, `deployment_tags` | The camera period, as in the Deployments table |
| `sequence_id`, `sequence_start`, `sequence_end` | Which sequence, and when. Empty if not grouped |
| `file_type` | image or video |
| `relative_path` | Path inside the deployment folder |
| `absolute_path` | Full path on the machine that ran the analysis |
| `datetime` | Capture time, camera local time. Empty if the file had no readable date |
| `image_width`, `image_height` | Size in pixels. Empty when the size was not recorded |
| `camera_make` | Camera manufacturer, from the file's own EXIF (`Make`), read once during analysis |
| `camera_model` | Camera model, from EXIF `Model`, read once during analysis |
| `ambient_temperature` | Temperature at capture, from EXIF `AmbientTemperature`, read once during analysis. The standard says degrees Celsius, but camera trap thermometers are rough, so treat it as indicative |
| `camera_serial` | The camera's serial number, from EXIF `BodySerialNumber`, read once during analysis. Useful to confirm which physical camera took the file |
| `observation_type` | What the file holds, taken from its strongest box: the one you verified yourself, or else the one the detector scored highest. For a video the boxes are its animals, one per track, whatever frame each was seen best on. The value is whatever the detector called it, so animal, person or vehicle for MegaDetector, or blank when no box passed. A box labelled blank or false detection, by the species model or by you, does not pass: see [how labels get cleaned up](../understanding/label-cleanup.md). The Detections table still has its row, with the detector's score |
| `detection_confidence` | How sure the detector was there is something there, for that same box. A verified box counts whatever its score, so this can sit below your [counting threshold](../understanding/confidence-and-verification.md) |
| `classification_label` | The species of that same strongest box, not the most confident species on the file. Empty for a person, a vehicle, or an animal that was never classified |
| `classification_confidence` | Score for that species. Always 1.0 when a human set the label. Empty when there is no species |
| `taxon_class` to `taxon_variant` | Taxonomy of that species, broad to specific. `taxon_variant` sits below species and is empty for most models. Only a species label fills the five ranks above it, so check these before you group by `classification_label` |
| `scientific_name` | Scientific name of that same box |
| `common_name` | Common name of that same box. Never empty on a file that holds something: it reads `Person`, `Vehicle` or `Animal` when there is no species |
| `all_labels` | Everything on the file, not only the strongest box: each species once, or the category for a box without one, sorted and separated by `\|`, for example `badger\|person\|red deer`. The same names as the Summary rows. A box you marked false is left out. Empty for a blank file |
| `is_verified` | TRUE if you verified this file: every box on it was verified, or, for a file with nothing on it, you verified that it is empty |
| `is_favorited` | TRUE if you marked the file as a favourite on the Labels page |
| `is_flagged` | TRUE if you flagged the file for review on the Labels page |
| `notes` | Your own notes |

Use `observation_type` to count empty files. In the Detections table, blank can be a `classification_label`: a box the species model set aside.

## Deployments

One row per camera period. This is your effort table.

| Column | Meaning |
|---|---|
| `deployment_id` | Identifier of the camera period |
| `site_name` | Name of the location |
| `latitude`, `longitude` | Location in decimal degrees |
| `site_elevation_m` | Elevation in metres, if you entered it |
| `site_habitat` | Habitat type, if you entered it |
| `site_notes` | Your notes on the site |
| `site_tags` | Your tags on the site |
| `deployment_start` | First day of the period |
| `deployment_end` | Last day, empty if the camera is still out |
| `trap_nights` | How long the camera was out: the days from its first file to its last, counting both ends. Not the number of days that produced photos. See [how trap nights are counted](../understanding/trap-nights.md) |
| `distance_reference_points` | Number of reference points set for [distance estimation](../guides/estimate-distances.mdx). Empty when none |
| `distance_average_error_m` | How far off the distances of this camera are on average, in metres, as shown when the points were saved |
| `deployment_notes` | Your notes on this deployment |
| `deployment_tags` | Your tags on this deployment |

## Folder runs

In the five tables a folder run writes, the site and camera period columns (`site_name` to `deployment_tags`, and `trap_nights`) are dropped because a folder run has no sites and no camera periods, and `notes` because nothing ever fills it. Everything else is the same as in a project, so `sequence_id` in the Files and Detections tables points at the rows of the Counts table. In the Excel workbook the sheets come in the same order as in a project, minus Deployments.

One thing to know about the times: a folder run has no timezone setting, so `sequence_start`, `sequence_end`, `max_n_time`, `first_arrival_time` and `datetime` carry a `+00:00` offset, and so do `frame_time`, `track_start_time` and `track_end_time`. The clock values are the camera's own; only the offset is a placeholder.

## Recognition file (JSON)

A folder run writes `addaxai-recognitions.json` into its output folder, and a project writes one into each deployment folder from the Export page. This is the file Timelapse reads.

It follows the MegaDetector output format, version 1.6, which is [documented here](https://microsoft.github.io/MegaDetector/output_format/). Six things are worth knowing on top of that spec:

1. The `info` block carries an extra `addaxai` section with the app version and the settings the run used, such as smoothing, rollup and the independence interval. So the file records how it was produced.
2. Each detection keeps only the top classification, not the full list the format allows.
3. Nothing is filtered by a threshold. Every detection AddaxAI stored is in the file.
4. File paths are relative to the folder the JSON sits in.
5. The `exif_metadata` block per photo is the file's raw EXIF, copied verbatim. A date correction made with Adjust dates does not change it: the corrected timestamps are in the `datetime` column of the files table, while this block stays in sync with what the photo files themselves say, which is also what Timelapse reads from them.
6. Your corrections are in it. A relabelled box carries the label you gave it, and every box has a `verified` flag. A box you rejected stays in the file with the label `false detection` and `verified: true`, so a program reading the file can tell it apart from a box the AI called an animal. The file is a snapshot: correct more, then export again to replace it.

## Image copies

Copies of your photos and videos, sorted into folders, for browsing or sharing in another program. A folder run writes them from its save step; a project writes them from the Export page, under "Image copies". Both show the same options.

What you get, in an `addaxai-media` folder inside the folder you choose:

- One folder per species, or nested by taxonomy (class, order, family, genus, species), or no species folders at all. Each file goes into one folder only, the species of its strongest detection, or the species its sequence was mostly verified as when "Keep sequences together" is on. People, vehicles and empty files get their own folders.
- Under the species folder, your own folder structure. A folder run keeps the subfolders of the folder it analysed. A project puts the deployment's folder name first, then its subfolders, so `wolf/CAM07/100RECNX/IMG_0012.JPG` says which camera the photo came from. With "Species folder last" the order flips: `CAM07/100RECNX/wolf/IMG_0012.JPG`. Two deployments whose folders have the same name land in the same folder, and a file that would overwrite another gets a `_2` suffix.
- The species in the photo metadata: the XMP subject tag, which digiKam, Lightroom and most photo managers read as keywords, plus a caption with the detections. A box you rejected is left out, and a video lists each animal once. A copy also keeps the original's own metadata (EXIF, XMP, IPTC, colour profile). A copy with boxes or blur drops the embedded thumbnail, because it would show the original pixels. Your originals are never changed, only the copies carry the tags.
- Optionally boxes drawn on each photo, and people and vehicles blurred. A video cannot be drawn on, so it gets a still image with the boxes next to it; with blur on, a video is written as its blurred still only.

You can narrow what is copied, in a folder run and in a project alike: to the labels you choose, to the files you liked or verified on the Labels page, and to a date range. A project with several cameras also lets you pick which of them. Both start with every label and every camera in, so check the count beside the options before you copy a whole project. A file without a capture time is left out as soon as a date is set. The folder tree, the count and the size of what will be written are shown beside the options before you start.

Exporting again into the same folder replaces its `addaxai-media` folder. Pick another folder if you want to keep both.

## Spatial

Projects can also export point layers for GIS tools such as QGIS and ArcGIS, as GeoPackage, GeoJSON or Shapefile (`spatial-<project>-<date>.gpkg`, `.geojson` or `.zip`). You get two layers: one point per camera, and one point per camera per species. Only the deployments you pick are in it, and deployments with no site coordinates are left out; the dialog says how many. Both layers count the same detections as the tables, so the species points of a camera add up to its total.

## Camtrap DP

Projects can also export Camtrap DP (`camtrap-dp-<project>-<date>.zip`), a standard format for camera trap data, for the deployments you pick. It uses its own column names and a fixed structure, so other tools and archives can read your data without knowing anything about AddaxAI. Use it when you share data or deposit it in a repository. What Camtrap DP calls an event is a sequence in AddaxAI: `eventID`, `eventStart` and `eventEnd` carry the sequence.

Each deployment runs from `deploymentStart` at 00:00 on the day of its first file to `deploymentEnd` at 00:00 on the day after its last file, so every capture on the last day sits inside the deployment.

A photo whose only animal is a species you left out of the species selection keeps its media row but gets no observation: an empty observation would claim there was nothing there.

For models that predict below species level (adult or juvenile fox, for example), `scientificName` always carries the real species name. The variant goes into `lifeStage` (adult, subadult, juvenile) or `sex` (female, male) when it fits those fields, and into `observationComments` otherwise.

What you set on the Counts page goes into the same fields: `sex`, `lifeStage` and `behavior` per row, and your note on the sequence into `observationComments` of each of its rows. Unknown stays empty. A favourite file gets `favorite` set to true in the media table.

An estimated distance goes into `individualPositionRadius`, in metres. It stays empty at 25 m or more, because that is a limit and not a distance.

A video is one media row, and each animal the AI followed through it is one media-level observation: `eventStart` and `eventEnd` are the seconds the animal was on screen, the box is the one from the frame it was seen best on, `individualID` names the animal within the video (the file's id and its `track_id`; it is the AI following one animal through one video, not a recognised individual, so an animal that leaves and comes back gets a new one), and `observationTags` carries the frame numbers (`frameStart`, `frameEnd`, `bboxFrame`, `frameRate`), since the standard has no field for them. The event-level row per species carries the count, MaxN or your own number, with `countMethod:MaxN` and the file and frame the MaxN was made on in its tags.

## AddaxAI bundle

A folder with your labels, corrections and counts for some or all deployments, which another AddaxAI opens. It is named after the project and ends in `.addaxai-bundle`. See [work as a team](../guides/work-as-a-team.mdx).

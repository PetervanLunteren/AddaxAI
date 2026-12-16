/**
 * Human description of what a sequence's files consist of:
 * "1 video", "12 images", or "2 videos and 2 images".
 *
 * Counts files, not frames (the sequence filmstrip used to mislabel its file
 * count as "frames"). Everything that isn't a video is counted as an image.
 */
import { t } from "i18next";

export function describeSequenceMedia(files: { file_type: string }[]): string {
  const videos = files.filter((f) => f.file_type === "video").length;
  const images = files.length - videos;
  const videoText = t("common.videoCount", {
    count: videos,
    defaultValue_one: "{{count}} video",
    defaultValue_other: "{{count}} videos",
  });
  const imageText = t("common.imageCount", {
    count: images,
    defaultValue_one: "{{count}} image",
    defaultValue_other: "{{count}} images",
  });
  if (videos > 0 && images > 0) {
    return t("common.listAnd", "{{items}} and {{last}}", { items: videoText, last: imageText });
  }
  return videos > 0 ? videoText : imageText;
}

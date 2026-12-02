"""Tests for the combined annotated_copies module.

Covers the four (draw_bboxes, anonymise) toggle combinations on a
single image, multi-placement under separation (one source ending up
in two label folders), the video best-frame routing, and the
file-level filter / missing-source / no-effect short-circuits.

We use small in-memory PIL images written to ``tmp_path`` rather than
shipping fixture JPEGs; the visual style is covered separately in
``test_visualisation_style.py`` and ``_visualisation_style.py``.
"""

from pathlib import Path

import exiftool
import pytest
from PIL import Image, ImageDraw

from app.ml.postprocessing_outputs._output_context import OutputContext
from app.ml.postprocessing_outputs._visualisation_style import render_metrics
from app.ml.postprocessing_outputs.annotated_copies import (
    _compute_pill_layout,
    _font,
    write_annotated_copies,
)
from app.ml.postprocessing_outputs.separate_folders import (
    separate_into_folders,
)
from tests.conftest import (
    make_deployment,
    make_detection,
    make_file,
    make_project,
    make_video_box,
)


def _write_jpeg(path: Path, size: tuple[int, int] = (200, 200)) -> str:
    """Create a tiny JPEG so PIL has something to open."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (180, 200, 220)).save(path, format="JPEG")
    return str(path)


def _ctx(output_root: Path, resolved: dict[str, list[Path]] | None = None) -> OutputContext:
    ctx = OutputContext(output_root=output_root)
    if resolved:
        ctx.resolved_paths.update(resolved)
    return ctx


def test_requires_at_least_one_effect(db, tmp_path):
    """Calling with both flags off is a programming error; the worker
    short-circuits before reaching the module."""
    project = make_project(db, name="empty-effects")
    with pytest.raises(ValueError, match="at least one"):
        write_annotated_copies(
            db,
            project.id,
            _ctx(tmp_path / "out"),
            draw_bboxes=False,
            anonymise=False,
            media_threshold=0.5,
        )


def test_visualise_only_writes_bboxes_and_skips_blur(db, tmp_path):
    project = make_project(db, name="vis-only", counting_threshold=0.5)
    dep = make_deployment(db, project_id=project.id)
    src = _write_jpeg(tmp_path / "src" / "animal.jpg")
    file = make_file(
        db, deployment_id=dep.id, file_path=src, observation_type="animal"
    )
    make_detection(db, file_id=file.id, category="animal", confidence=0.9, label="dog")

    target = tmp_path / "out"
    result = write_annotated_copies(
        db,
        project.id,
        _ctx(target),
        draw_bboxes=True,
        anonymise=False,
        media_threshold=0.5,
    )

    assert result.written_count == 1
    assert result.bbox_count == 1
    assert result.blurred_box_count == 0
    assert (target / "animal.jpg").is_file()


def test_annotated_copy_keeps_the_source_xmp_iptc_and_drops_the_thumbnail(
    db, tmp_path
):
    """A re-encoded copy carries the original's whole metadata, not just
    its EXIF block: keywords and creator from a photo manager survive.
    Its embedded thumbnail does not, because it shows the original
    pixels, which is an unblurred person on a blurred copy. AddaxAI's
    species replace an existing subject list, as on a plain copy."""
    src_path = tmp_path / "src" / "tagged.jpg"
    src_path.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    exif[0x010F] = "RECONYX"                 # Make
    Image.new("RGB", (200, 200), (180, 200, 220)).save(
        src_path, format="JPEG", exif=exif
    )
    thumb = tmp_path / "src" / "thumb.jpg"
    Image.new("RGB", (20, 20), (10, 10, 10)).save(thumb, format="JPEG")
    with exiftool.ExifToolHelper() as et:
        et.set_tags(
            [str(src_path)],
            tags={
                "XMP-dc:Creator": "Field team",
                "IPTC:Keywords": "stump",
                "XMP-dc:Subject": "old keyword",
            },
            params=["-overwrite_original"],
        )
        et.execute(f"-ThumbnailImage<={thumb}", "-overwrite_original", str(src_path))

    project = make_project(db, name="xmp-keep", counting_threshold=0.5)
    dep = make_deployment(db, project_id=project.id)
    file = make_file(
        db, deployment_id=dep.id, file_path=str(src_path), observation_type="animal"
    )
    make_detection(
        db, file_id=file.id, category="animal", confidence=0.9, label="dog",
        common_name="Dog",
    )

    target = tmp_path / "out"
    result = write_annotated_copies(
        db,
        project.id,
        _ctx(target),
        draw_bboxes=True,
        anonymise=False,
        media_threshold=0.5,
    )

    assert result.written_count == 1
    with exiftool.ExifToolHelper() as et:
        source_tags = et.get_tags([str(src_path)], ["EXIF:ThumbnailImage"])[0]
        copied = et.get_tags(
            [str(target / "tagged.jpg")],
            ["EXIF:Make", "XMP:Creator", "IPTC:Keywords", "XMP:Subject",
             "EXIF:ThumbnailImage"],
        )[0]
    assert "EXIF:ThumbnailImage" in source_tags
    assert copied["EXIF:Make"] == "RECONYX"
    assert copied["XMP:Creator"] == "Field team"
    assert copied["IPTC:Keywords"] == "stump"
    assert copied["XMP:Subject"] == "Dog"
    assert "EXIF:ThumbnailImage" not in copied


def test_annotated_copy_keeps_the_source_exif(db, tmp_path):
    """The re-encode must carry the camera's own EXIF into the copy.
    PIL strips it on save unless the raw bytes are passed back; losing
    it breaks Timelapse date reading on copies and drops the camera
    metadata this project exports."""
    src_path = tmp_path / "src" / "with-exif.jpg"
    src_path.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    exif[0x010F] = "RECONYX"                 # Make
    exif[0x0110] = "HC600 HYPERFIRE"         # Model
    exif[0x0132] = "2024:06:15 09:00:00"     # DateTime
    Image.new("RGB", (200, 200), (180, 200, 220)).save(
        src_path, format="JPEG", exif=exif
    )

    project = make_project(db, name="exif-keep", counting_threshold=0.5)
    dep = make_deployment(db, project_id=project.id)
    file = make_file(
        db, deployment_id=dep.id, file_path=str(src_path), observation_type="animal"
    )
    make_detection(db, file_id=file.id, category="animal", confidence=0.9, label="dog")

    target = tmp_path / "out"
    result = write_annotated_copies(
        db,
        project.id,
        _ctx(target),
        draw_bboxes=True,
        anonymise=False,
        media_threshold=0.5,
    )

    assert result.written_count == 1
    with Image.open(target / "with-exif.jpg") as copy:
        copied = copy.getexif()
    assert copied[0x010F] == "RECONYX"
    assert copied[0x0110] == "HC600 HYPERFIRE"
    assert copied[0x0132] == "2024:06:15 09:00:00"


def test_annotated_copy_of_exifless_source_still_saves(db, tmp_path):
    """A source with no EXIF at all (the pre-fix common case) must keep
    working: plain save, no exif kwarg, no crash."""
    project = make_project(db, name="exif-none", counting_threshold=0.5)
    dep = make_deployment(db, project_id=project.id)
    src = _write_jpeg(tmp_path / "src" / "bare.jpg")
    file = make_file(
        db, deployment_id=dep.id, file_path=src, observation_type="animal"
    )
    make_detection(db, file_id=file.id, category="animal", confidence=0.9, label="dog")

    result = write_annotated_copies(
        db,
        project.id,
        _ctx(tmp_path / "out"),
        draw_bboxes=True,
        anonymise=False,
        media_threshold=0.5,
    )
    assert result.written_count == 1
    assert (tmp_path / "out" / "bare.jpg").is_file()


def test_anonymise_only_writes_blur_and_skips_bboxes(db, tmp_path):
    project = make_project(db, name="blur-only", counting_threshold=0.5)
    dep = make_deployment(db, project_id=project.id)
    src = _write_jpeg(tmp_path / "src" / "person.jpg")
    file = make_file(
        db, deployment_id=dep.id, file_path=src, observation_type="human"
    )
    make_detection(db, file_id=file.id, category="person", confidence=0.95)

    target = tmp_path / "out"
    result = write_annotated_copies(
        db,
        project.id,
        _ctx(target),
        draw_bboxes=False,
        anonymise=True,
        media_threshold=0.5,
    )

    assert result.written_count == 1
    assert result.blurred_box_count == 1
    assert result.bbox_count == 0


def test_combined_writes_one_image_with_blur_and_bboxes(db, tmp_path):
    """Both flags on: one image per source, blurred first, then boxes
    drawn over the obscured pixels. Counts both effects."""
    project = make_project(db, name="combined", counting_threshold=0.5)
    dep = make_deployment(db, project_id=project.id)
    src = _write_jpeg(tmp_path / "src" / "mixed.jpg")
    file = make_file(
        db, deployment_id=dep.id, file_path=src, observation_type="animal"
    )
    make_detection(
        db, file_id=file.id, category="animal", confidence=0.95, label="dog"
    )
    make_detection(
        db,
        file_id=file.id,
        category="person",
        confidence=0.9,
        bbox_x=0.6,
        bbox_y=0.2,
        bbox_width=0.2,
        bbox_height=0.4,
    )

    target = tmp_path / "out"
    result = write_annotated_copies(
        db,
        project.id,
        _ctx(target),
        draw_bboxes=True,
        anonymise=True,
        media_threshold=0.5,
    )

    assert result.written_count == 1
    assert result.bbox_count == 2  # animal + person both drawn
    assert result.blurred_box_count == 1  # person bbox blurred
    assert (target / "mixed.jpg").is_file()


def test_no_separation_fallback_uses_output_root(db, tmp_path):
    """With no resolved paths on the context, the destination is
    ``output_root/<original_name>``."""
    project = make_project(db, name="no-sep", counting_threshold=0.5)
    dep = make_deployment(db, project_id=project.id)
    src = _write_jpeg(tmp_path / "src" / "IMG_001.jpg")
    file = make_file(
        db, deployment_id=dep.id, file_path=src, observation_type="animal"
    )
    make_detection(db, file_id=file.id, category="animal", confidence=0.9, label="dog")

    target = tmp_path / "out"
    write_annotated_copies(
        db,
        project.id,
        _ctx(target),
        draw_bboxes=True,
        anonymise=False,
        media_threshold=0.5,
    )
    assert (target / "IMG_001.jpg").is_file()


def test_multi_placement_writes_to_every_destination(db, tmp_path):
    """When separation placed the file in two label folders, the
    annotated copy is written to both."""
    project = make_project(db, name="multi-placement", counting_threshold=0.5)
    dep = make_deployment(db, project_id=project.id)
    src = _write_jpeg(tmp_path / "src" / "multi.jpg")
    file = make_file(
        db, deployment_id=dep.id, file_path=src, observation_type="animal"
    )
    make_detection(db, file_id=file.id, category="animal", confidence=0.95, label="dog")
    make_detection(db, file_id=file.id, category="animal", confidence=0.85, label="wolf")

    target = tmp_path / "out"
    # Pretend separation already placed copies; the resolved paths must
    # exist on disk because PIL would otherwise refuse to overwrite a
    # nonexistent file's parent... actually PIL.save creates files, but
    # we need the parent folder to exist.
    dog_dst = target / "dog" / "multi.jpg"
    wolf_dst = target / "wolf" / "multi.jpg"
    dog_dst.parent.mkdir(parents=True, exist_ok=True)
    wolf_dst.parent.mkdir(parents=True, exist_ok=True)

    ctx = _ctx(target, {file.id: [dog_dst, wolf_dst]})
    result = write_annotated_copies(
        db,
        project.id,
        ctx,
        draw_bboxes=True,
        anonymise=False,
        media_threshold=0.5,
    )

    assert result.written_count == 2
    assert dog_dst.is_file()
    assert wolf_dst.is_file()


def _video_with_best_frame(db, tmp_path, dep_id, *, confidence=0.95):
    """A video row whose best frame is a real JPEG, with one dog box on
    that frame. The container need not exist: annotation reads pixels
    from the best frame only."""
    best_frame = _write_jpeg(tmp_path / "cache" / "frame000001.jpg")
    file = make_file(
        db,
        deployment_id=dep_id,
        file_path=str(tmp_path / "src" / "clip.mp4"),
        file_type="video",
        file_format="mp4",
        observation_type="animal",
        best_frame_number=1,
        best_frame_path=best_frame,
    )
    make_detection(
        db,
        file_id=file.id,
        category="animal",
        confidence=confidence,
        label="dog",
        frame_number=1,
    )
    return file


def test_video_annotated_still_lands_beside_the_placed_container(db, tmp_path):
    """Separation copied the container to ``dog/clip.mp4`` and recorded
    that path. Annotation writes the boxed best frame beside it as
    ``dog/clip_still.jpg`` and leaves the container alone. The ``_still``
    suffix matters: a plain ``.jpg`` swap collides with a photo the camera
    shot next to the clip."""
    project = make_project(db, name="video-anno", counting_threshold=0.5)
    dep = make_deployment(db, project_id=project.id)
    file = _video_with_best_frame(db, tmp_path, dep.id)

    target = tmp_path / "out"
    placed = target / "dog" / "clip.mp4"
    placed.parent.mkdir(parents=True, exist_ok=True)
    placed.write_bytes(b"container-bytes")
    ctx = _ctx(target, {file.id: [placed]})
    ctx.record_still(file.id, target / "dog" / "clip_still.jpg")
    result = write_annotated_copies(
        db,
        project.id,
        ctx,
        draw_bboxes=True,
        anonymise=False,
        media_threshold=0.5,
    )

    assert result.written_count == 1
    assert (target / "dog" / "clip_still.jpg").is_file()
    assert placed.read_bytes() == b"container-bytes"
    assert not (target / "dog" / "clip.jpg").exists()


def test_video_placed_as_a_still_is_annotated_in_place(db, tmp_path):
    """Blur mode: separation placed the still itself (``clip_still.jpg``),
    so annotation overwrites that file and never creates a container."""
    project = make_project(db, name="video-still", counting_threshold=0.5)
    dep = make_deployment(db, project_id=project.id)
    file = _video_with_best_frame(db, tmp_path, dep.id)

    target = tmp_path / "out"
    placed = target / "dog" / "clip_still.jpg"
    placed.parent.mkdir(parents=True, exist_ok=True)
    ctx = _ctx(target, {file.id: [placed]})
    result = write_annotated_copies(
        db,
        project.id,
        ctx,
        draw_bboxes=True,
        anonymise=False,
        media_threshold=0.5,
    )

    assert result.written_count == 1
    assert placed.is_file()
    assert not (target / "dog" / "clip.mp4").exists()


def test_a_video_whose_stored_cover_is_gone_is_drawn_on_its_decoded_frame(
    db, tmp_path, monkeypatch
):
    """The stored cover lives in the deployment's `.addaxai` folder, which
    a bundle without photos does not bring. The boxes are then drawn on
    the cover frame decoded from the clip, instead of the video being
    reported as missing."""
    import io

    from PIL import Image

    from app.services import video_frame_service

    def fake_decode(path, frame_number, rate):
        buf = io.BytesIO()
        Image.new("RGB", (200, 200), (20, 200, 20)).save(buf, "JPEG")
        return buf.getvalue()

    monkeypatch.setattr(video_frame_service, "decode_frame_jpeg", fake_decode)
    project = make_project(db, name="video-decoded", counting_threshold=0.5)
    dep = make_deployment(db, project_id=project.id)
    file = _video_with_best_frame(db, tmp_path, dep.id)
    Path(file.best_frame_path).unlink()

    target = tmp_path / "out"
    placed = target / "dog" / "clip_still.jpg"
    placed.parent.mkdir(parents=True, exist_ok=True)
    result = write_annotated_copies(
        db,
        project.id,
        _ctx(target, {file.id: [placed]}),
        draw_bboxes=True,
        anonymise=False,
        media_threshold=0.5,
    )

    assert result.written_count == 1 and result.skipped_missing_source == 0
    with Image.open(placed) as still:
        assert still.size == (200, 200)
        assert still.getpixel((5, 5))[1] > 150


def test_placed_video_with_nothing_to_draw_gets_no_still(db, tmp_path):
    """Deferred mode (``copy_unchanged``): an image with no effect is
    plain-copied so it is not left missing, but a video's container was
    copied by separation already, and the still beside it exists only to
    carry boxes. Nothing to draw, nothing to write."""
    project = make_project(db, name="video-nodraw", counting_threshold=0.5)
    dep = make_deployment(db, project_id=project.id)
    # Below the media threshold: the clip is placed (blank, empties on)
    # but there is no box to draw.
    file = _video_with_best_frame(db, tmp_path, dep.id, confidence=0.2)

    target = tmp_path / "out"
    placed = target / "blank" / "clip.mp4"
    placed.parent.mkdir(parents=True, exist_ok=True)
    placed.write_bytes(b"container-bytes")
    ctx = _ctx(target, {file.id: [placed]})
    ctx.record_still(file.id, target / "blank" / "clip_still.jpg")
    result = write_annotated_copies(
        db,
        project.id,
        ctx,
        draw_bboxes=True,
        anonymise=False,
        media_threshold=0.5,
        copy_unchanged=True,
    )

    assert result.skipped_no_change == 1
    assert result.written_count == 0
    assert not (target / "blank" / "clip_still.jpg").exists()
    assert placed.read_bytes() == b"container-bytes"


def test_placed_still_with_nothing_to_blur_is_plain_copied(db, tmp_path):
    """Blur mode, deferred: the still is a deferred write like an
    image's. An animal-only clip has nothing to blur, so the best frame
    is copied to the placed still unchanged rather than left missing."""
    project = make_project(db, name="video-noblur", counting_threshold=0.5)
    dep = make_deployment(db, project_id=project.id)
    file = _video_with_best_frame(db, tmp_path, dep.id)

    target = tmp_path / "out"
    placed = target / "dog" / "clip_still.jpg"
    placed.parent.mkdir(parents=True, exist_ok=True)
    ctx = _ctx(target, {file.id: [placed]})
    result = write_annotated_copies(
        db,
        project.id,
        ctx,
        draw_bboxes=False,
        anonymise=True,
        media_threshold=0.5,
        copy_unchanged=True,
    )

    assert result.skipped_no_change == 1
    assert result.written_count == 0
    assert placed.is_file()
    assert not (target / "dog" / "clip.mp4").exists()


def test_no_change_skip_when_only_anonymise_and_no_targets(db, tmp_path):
    """Anonymise only + an animal-only file (no person / vehicle) → no
    visible change, file skipped to avoid identical copies."""
    project = make_project(db, name="no-targets", counting_threshold=0.5)
    dep = make_deployment(db, project_id=project.id)
    src = _write_jpeg(tmp_path / "src" / "fox.jpg")
    file = make_file(
        db, deployment_id=dep.id, file_path=src, observation_type="animal"
    )
    make_detection(db, file_id=file.id, category="animal", confidence=0.9, label="fox")

    target = tmp_path / "out"
    result = write_annotated_copies(
        db,
        project.id,
        _ctx(target),
        draw_bboxes=False,
        anonymise=True,
        media_threshold=0.5,
    )

    assert result.written_count == 0
    assert result.skipped_no_change == 1
    assert not (target / "fox.jpg").exists()


def test_missing_source_is_skipped(db, tmp_path):
    project = make_project(db, name="missing-src", counting_threshold=0.5)
    dep = make_deployment(db, project_id=project.id)
    # File row points at a path that doesn't exist on disk.
    file = make_file(
        db,
        deployment_id=dep.id,
        file_path=str(tmp_path / "nope" / "ghost.jpg"),
        observation_type="animal",
    )
    make_detection(db, file_id=file.id, category="animal", confidence=0.9, label="dog")

    target = tmp_path / "out"
    result = write_annotated_copies(
        db,
        project.id,
        _ctx(target),
        draw_bboxes=True,
        anonymise=False,
        media_threshold=0.5,
    )

    assert result.written_count == 0
    assert result.skipped_missing_source == 1
    # Listed by path, in separation's words, so the completion dialog
    # shows the file once whichever module noticed it.
    assert result.errors == [f"Source file no longer on disk: {file.file_path}"]


def test_excluded_label_skips_file(db, tmp_path):
    """File-level filter drops animal files whose every passing label
    is in the exclusion set — same rule as separate_folders."""
    project = make_project(db, name="excl", counting_threshold=0.5)
    dep = make_deployment(db, project_id=project.id)
    src = _write_jpeg(tmp_path / "src" / "dog.jpg")
    file = make_file(
        db, deployment_id=dep.id, file_path=src, observation_type="animal"
    )
    make_detection(db, file_id=file.id, category="animal", confidence=0.9, label="dog")

    target = tmp_path / "out"
    result = write_annotated_copies(
        db,
        project.id,
        _ctx(target),
        draw_bboxes=True,
        anonymise=False,
        excluded_label_ids=frozenset({"dog"}),
        media_threshold=0.5,
    )

    assert result.written_count == 0
    assert result.skipped_excluded == 1
    assert not (target / "dog.jpg").exists()


def test_deferred_separation_writes_each_file_once(db, tmp_path):
    """Both separate + annotate: separation defers the bytes
    (place_files=False), annotation owns every write. An effect file is
    written by annotation; a placed no-effect file (blank, kept via
    include_empty) is plain-copied by annotation, not left missing. No
    file is written twice."""
    project = make_project(db, name="deferred", counting_threshold=0.5)
    dep = make_deployment(db, project_id=project.id)

    animal_src = _write_jpeg(tmp_path / "src" / "animal.jpg")
    animal = make_file(
        db, deployment_id=dep.id, file_path=animal_src,
        observation_type="animal",
    )
    make_detection(
        db, file_id=animal.id, category="animal", confidence=0.9, label="dog"
    )

    blank_src = _write_jpeg(tmp_path / "src" / "blank.jpg")
    blank = make_file(
        db, deployment_id=dep.id, file_path=blank_src,
        observation_type="blank",
    )  # no detections → nothing to draw

    media_root = tmp_path / "out" / "addaxai-media"
    ctx = OutputContext(output_root=media_root)

    sep = separate_into_folders(
        db, project.id, ctx,
        media_threshold=0.5, group_by="none",
        include_empty=True, group_sequences=False,
        place_files=False,
    )
    # Placements were planned for both files, but nothing is on disk yet.
    assert ctx.resolved_for(animal.id)
    assert ctx.resolved_for(blank.id)
    for dests in (ctx.resolved_for(animal.id), ctx.resolved_for(blank.id)):
        assert not dests[0].exists()

    ann = write_annotated_copies(
        db, project.id, ctx,
        media_threshold=0.5, draw_bboxes=True, anonymise=False,
        copy_unchanged=True,
    )

    # Effect file drawn; blank plain-copied (still counted no-change).
    assert ann.written_count == 1
    assert ann.bbox_count == 1
    assert ann.skipped_no_change == 1
    assert ctx.resolved_for(animal.id)[0].is_file()
    assert ctx.resolved_for(blank.id)[0].is_file()
    # Separation counted both placements, so the summary is unchanged.
    assert sep.copied_count == 2


def test_unknown_project_raises(db, tmp_path):
    with pytest.raises(ValueError, match="not found"):
        write_annotated_copies(
            db,
            "no-such-id",
            _ctx(tmp_path / "out"),
            draw_bboxes=True,
            anonymise=False,
            media_threshold=0.5,
        )


def test_a_rejected_box_is_not_drawn(db, tmp_path):
    """The app's canvas never outlines a box a person rejected
    (`passesDrawFilter` rule 1); the annotated copy applies the same
    rule, or the JPEG shows a "false detection" box the app denies
    exists. The blur pass deliberately keeps rejected person boxes."""
    project = make_project(db, name="vis-reject", counting_threshold=0.5)
    dep = make_deployment(db, project_id=project.id)
    src = _write_jpeg(tmp_path / "src" / "animal.jpg")
    file = make_file(
        db, deployment_id=dep.id, file_path=src, observation_type="animal"
    )
    make_detection(db, file_id=file.id, category="animal", confidence=0.9, label="dog")
    make_detection(
        db, file_id=file.id, category="animal", confidence=0.8,
        label="false detection", verified=True,
    )

    target = tmp_path / "out"
    result = write_annotated_copies(
        db,
        project.id,
        _ctx(target),
        draw_bboxes=True,
        anonymise=False,
        media_threshold=0.5,
    )

    assert result.written_count == 1
    assert result.bbox_count == 1


def _clip_on_disk(db, tmp_path, dep_id, name, frame_name):
    """A video whose container exists, with a dog box (a one-frame
    track, so a card) on its cover frame."""
    src = tmp_path / "src" / name
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(name.encode())
    file = make_file(
        db,
        deployment_id=dep_id,
        file_path=str(src),
        file_type="video",
        file_format=src.suffix[1:],
        observation_type="animal",
        best_frame_number=0,
        best_frame_path=_write_jpeg(tmp_path / "cache" / frame_name),
    )
    make_video_box(
        db, file_id=file.id, category="animal", confidence=0.9, label="dog",
        frame_number=0,
    )
    return file


def _separate_then_annotate(db, project_id, tmp_path):
    """The worker's deferred pairing: separation plans and copies the
    containers, annotation writes every image."""
    ctx = OutputContext(output_root=tmp_path / "out")
    separate_into_folders(
        db, project_id, ctx, media_threshold=0.5, group_by="flat",
        place_files=False,
    )
    write_annotated_copies(
        db, project_id, ctx, media_threshold=0.5, draw_bboxes=True,
        anonymise=False, copy_unchanged=True,
    )
    return sorted(p.name for p in (tmp_path / "out" / "dog").iterdir())


def test_two_clips_with_one_stem_get_two_stills(db, tmp_path):
    """``clip.mp4`` and ``clip.MOV`` in one folder are two containers, so
    they need two stills. Deriving the still's name in annotation from
    the container's name gave both ``clip_still.jpg`` and the second
    overwrote the first; separation now allocates the still's name with
    every other name it hands out."""
    project = make_project(db, name="two-stems", counting_threshold=0.5)
    dep = make_deployment(
        db, project_id=project.id, folder_path=str(tmp_path / "src")
    )
    _clip_on_disk(db, tmp_path, dep.id, "clip.mp4", "a.jpg")
    _clip_on_disk(db, tmp_path, dep.id, "clip.MOV", "b.jpg")

    files = _separate_then_annotate(db, project.id, tmp_path)

    assert files == ["clip.MOV", "clip.mp4", "clip_still.jpg", "clip_still_2.jpg"]


def test_a_photo_named_like_a_still_keeps_its_own_copy(db, tmp_path):
    """A source photo literally called ``clip_still.jpg`` beside
    ``clip.mp4`` must not share a name with the clip's still: one of the
    two copies silently replaced the other."""
    project = make_project(db, name="still-name", counting_threshold=0.5)
    dep = make_deployment(
        db, project_id=project.id, folder_path=str(tmp_path / "src")
    )
    _clip_on_disk(db, tmp_path, dep.id, "clip.mp4", "a.jpg")
    photo = make_file(
        db,
        deployment_id=dep.id,
        file_path=_write_jpeg(tmp_path / "src" / "clip_still.jpg"),
        observation_type="animal",
    )
    make_detection(
        db, file_id=photo.id, category="animal", confidence=0.9, label="dog"
    )

    files = _separate_then_annotate(db, project.id, tmp_path)

    assert len(files) == 3, files
    assert "clip.mp4" in files and "clip_still.jpg" in files


def test_rotated_source_is_drawn_upright_and_saved_with_orientation_one(
    db, tmp_path
):
    """MegaDetector found the boxes on the EXIF-rotated pixels, so the
    copy is drawn on those and saved as the upright picture. Its
    orientation tag must then say 1, through both the Pillow save and
    the exiftool metadata copy, or a viewer rotates it a second time.
    The camera's other tags still come along."""
    src_path = tmp_path / "src" / "sideways.jpg"
    src_path.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    exif[0x010F] = "RECONYX"   # Make
    exif[0x0112] = 6           # Orientation: stored on its side
    # Landscape pixels on disk; orientation 6 makes it a portrait photo.
    Image.new("RGB", (200, 120), (180, 200, 220)).save(
        src_path, format="JPEG", exif=exif
    )

    project = make_project(db, name="rotated", counting_threshold=0.5)
    dep = make_deployment(db, project_id=project.id)
    file = make_file(
        db, deployment_id=dep.id, file_path=str(src_path), observation_type="animal"
    )
    make_detection(
        db, file_id=file.id, category="animal", confidence=0.9, label="dog",
        common_name="Dog",
    )

    target = tmp_path / "out"
    result = write_annotated_copies(
        db,
        project.id,
        _ctx(target),
        draw_bboxes=True,
        anonymise=False,
        media_threshold=0.5,
    )
    assert result.bbox_count == 1
    copy = target / "sideways.jpg"
    with Image.open(copy) as img:
        assert img.size == (120, 200)
    with exiftool.ExifToolHelper() as et:
        tags = et.get_tags([str(copy)], tags=["EXIF:Orientation", "EXIF:Make"])[0]
    assert tags.get("EXIF:Orientation", 1) == 1
    assert tags["EXIF:Make"] == "RECONYX"


def test_a_box_with_a_distance_gets_a_third_label_line(db):
    """The burned-in label follows the app's: category, species, distance,
    and a pill one line taller for the distance. Without one, two lines."""
    m = render_metrics(1920, 1080)
    draw = ImageDraw.Draw(Image.new("RGBA", (1920, 1080)))
    project = make_project(db)
    dep = make_deployment(db, project_id=project.id)
    photo = make_file(db, deployment_id=dep.id)

    def layout(**kw):
        box = make_detection(
            db, file_id=photo.id, confidence=0.93, label="red fox",
            common_name="red fox", label_confidence=0.8, **kw,
        )
        return _compute_pill_layout(draw, box, m, _font(m.font), "common", {})

    two = layout()
    three = layout(distance_m=12.3)
    far = layout(distance_m=25.0)

    assert two.lines == ["Animal 93%", "Red fox 80%"]
    assert three.lines == ["Animal 93%", "Red fox 80%", "12 m"]
    assert far.lines[-1] == "25+ m"
    assert three.pill_height - two.pill_height == m.font + m.line_gap

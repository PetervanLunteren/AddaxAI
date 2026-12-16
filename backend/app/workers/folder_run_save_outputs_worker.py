"""Worker for the folder-run Save outputs job and the project image
copies export.

The Save step on the folder-run stepper kicks off a job rather than
running synchronously, so the frontend can render a blocking progress
modal with per-module status and a Cancel button. Each enabled module
runs sequentially in an executor; progress events are emitted on the
WebSocket between modules so the UI can update the checklist in real
time.

A project's "Image copies" export (``POST .../export/media/prepare``)
runs the same job with only the media modules ticked, a ``MediaScope``
narrowing the files, and the deployment folder name in the layout. The
worker does not branch on which of the two it is: the payload says what
to run, and ``project.mode`` says how to lay the copies out.

Cancellation is checked between modules and, through the per-file
progress callback, inside the two file-copying modules, so a
project-sized copy stops within one file of the click. The tables and
the recognition JSON check per row and per file (``check_cancelled``). A cancelled
run leaves a half-written tree behind under the marker; the next save
into that folder wipes it first.

Module sequencing matters: ``separate_folders`` runs first so the
shared ``OutputContext`` knows where each file ended up, then
``annotated_copies`` reads those placements and writes the
combined-effect image into each one. Media copies land under the
``addaxai-media`` subfolder of the output dir; the loose data exports
(``addaxai-*.csv`` / ``.tsv`` / ``.xlsx`` / ``.json`` / ``.txt``) go at the
output root, which defaults to the source folder itself.

The job's ``result`` payload mirrors the per-module dataclass dicts so
the completion modal in the UI can render summary panels directly.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.crud import job as job_crud
from app.api.crud import project as project_crud
from app.core.confidence import DEFAULT_COUNTING_THRESHOLD
from app.core.job_cancellation import (
    JobCancelledError,
    clear_cancel,
    is_cancel_requested,
)
from app.core.logging_config import get_logger
from app.core.progress_text import progress_text
from app.core.websocket_manager import ws_manager
from app.db.base import get_db
from app.ml.postprocessing_outputs._output_context import (
    MEDIA_SUBDIR,
    OutputContext,
)
from app.ml.postprocessing_outputs._scope import MediaScope
from app.ml.postprocessing_outputs.annotated_copies import (
    write_annotated_copies,
)
from app.ml.postprocessing_outputs.recognition_json import (
    write_recognition_json,
)
from app.ml.postprocessing_outputs.run_readme import write_run_readme
from app.ml.postprocessing_outputs.separate_folders import (
    keeps_deployment_folder,
    separate_into_folders,
)
from app.ml.postprocessing_outputs.tables_csv import (
    write_tables_csv,
)
from app.ml.postprocessing_outputs.tables_xlsx import (
    write_tables_xlsx,
)
from app.models import Deployment
from app.services.folder_scanner import OUTPUT_DIR_MARKER
from app.utils.fs_remove import safe_rmtree
from app.utils.process_memory import rss_mb

logger = get_logger(__name__)


# Module ids — match the keys the frontend expects on the result payload
# and the labels in the progress events. The order here is the order
# the worker runs them in. ``separate_folders`` must come before
# ``annotated_copies`` so the shared ``OutputContext`` is populated
# before any module that consumes it.
_MODULE_ORDER: tuple[str, ...] = (
    "separate_folders",
    "annotated_copies",
    "recognition_json",
    "csv",
    "tsv",
    "xlsx",
    "run_readme",
)

# User-facing names for the progress messages.
_MODULE_LABELS: dict[str, str] = {
    "separate_folders": progress_text("save.separate", "Separating files"),
    "annotated_copies": progress_text("save.annotated", "Writing annotated copies"),
    "recognition_json": progress_text("save.recognition", "Writing recognition JSON"),
    "csv": progress_text("save.csv", "Writing CSV"),
    "tsv": progress_text("save.tsv", "Writing TSV"),
    "xlsx": progress_text("save.xlsx", "Writing XLSX"),
    "run_readme": progress_text("save.readme", "Writing run details"),
}


def _rss_for_log() -> str:
    """Current RSS formatted for a log line; 'unknown' when unreadable."""
    value = rss_mb()
    return f"{value:.0f}" if value is not None else "unknown"


def _check_cancelled(job_id: str) -> None:
    if is_cancel_requested(job_id):
        raise JobCancelledError()


def _require_source_folders(db: Session, project_id: str, scope: MediaScope) -> None:
    """Raise when a folder to copy from is not there (an unplugged drive, a
    moved folder). Runs before the earlier copies are cleared, or a save
    would replace them with nothing."""
    folders = db.scalars(
        select(Deployment.folder_path)
        .where(Deployment.project_id == project_id)
        .where(*scope.deployment_clauses())
    )
    missing = [f for f in folders if f and not Path(f).is_dir()]
    if missing:
        more = f" and {len(missing) - 1} more" if len(missing) > 1 else ""
        raise FileNotFoundError(
            f"Source folder not found: {missing[0]}{more}. Connect its drive "
            "and try again. Nothing was changed."
        )


async def process_save_outputs_job(job_id: str) -> None:
    """Run the picked postprocess modules for a folder-run save job."""
    db = next(get_db())
    try:
        job = job_crud.get_job(db, job_id)
        if job is None:
            raise ValueError(f"Job not found: {job_id}")

        payload = job.payload or {}
        # A folder-run save names its project `run_id`; the project
        # media export names it `project_id`. Same row, same job.
        project_id = payload.get("project_id") or payload.get("run_id")
        output_dir = payload.get("output_dir")
        if not project_id or not output_dir:
            raise ValueError(
                "Missing project_id / output_dir on save-outputs job payload"
            )

        project = project_crud.get_project(db, project_id)
        if project is None:
            raise ValueError(f"Project not found: {project_id}")

        # Which files, and how they are laid out. A folder-run payload
        # without filters yields the everything-scope; the layout rule
        # lives next to `build_deployment_folders`.
        scope = MediaScope.from_payload(payload)
        deployment_folder_in_path = keeps_deployment_folder(project.mode)

        # Layout: loose ``addaxai-*`` data files at the output root
        # (which defaults to the source folder itself), media copies
        # under the ``addaxai-media`` subfolder.
        output_root = Path(output_dir)
        output_root.mkdir(parents=True, exist_ok=True)
        media_root = output_root / MEDIA_SUBDIR
        ctx = OutputContext(output_root=media_root)

        draw_bboxes = bool(payload.get("draw_bboxes"))
        anonymise = bool(payload.get("anonymise"))
        # Media-output confidence from the Save step. Scopes the media
        # modules only; the data tables use the project's counting
        # threshold and the recognition JSON is complete.
        # Falls back to the schema default for jobs enqueued by an older
        # frontend that did not send the field.
        media_threshold = float(
            payload.get("media_threshold", DEFAULT_COUNTING_THRESHOLD)
        )
        media_active = bool(
            payload.get("separate_folders") or draw_bboxes or anonymise
        )
        loop = asyncio.get_event_loop()
        if media_active:
            await loop.run_in_executor(
                None, _require_source_folders, db, project_id, scope
            )
            # Rebuild the media tree from scratch. A save only ever
            # places copies, so the tree holds nothing the user can
            # lose, and without this every retry of a failed save
            # re-copies each file under a `_2` / `_3` name (the
            # destinations from the earlier attempt already exist), and
            # a re-save with different grouping interleaves the old
            # layout with the new one. The marker check is the
            # ownership proof: a folder we did not stamp is left alone.
            # This wipe is one of the reasons there is no move mode: the
            # moved originals would live in this tree, and the next save
            # would delete them (see the separate_folders docstring).
            owned = (media_root / OUTPUT_DIR_MARKER).is_file()
            if owned:
                # Off the event loop: a project-sized tree, possibly on
                # a network drive, would otherwise freeze every request
                # for as long as the delete takes.
                cleared = await loop.run_in_executor(
                    None, safe_rmtree, media_root
                )
                if not cleared:
                    logger.warning(
                        f"Could not fully clear {media_root}; retried "
                        f"copies may get suffixed names"
                    )
            # Mark the media folder so future scans (preview + the
            # analysis worker's input enumeration) skip it — its
            # separated / annotated copies must never be re-ingested as
            # input media. Only the media subfolder gets the marker:
            # marking the output root would make re-scans skip the whole
            # source folder when the default (source root) is used.
            #
            # Ownership rules, all load-bearing (2026-08 e2e pass):
            # - This worker is the ONLY writer of the marker. The save
            #   endpoint must never stamp it: the marker is the wipe's
            #   proof of ownership, so stamping before the check above
            #   would hand that proof to a pre-existing addaxai-media
            #   the app never created, and the wipe would delete the
            #   user's files.
            # - A pre-existing UNMARKED addaxai-media is never stamped
            #   either, or the next save would wipe it — same loss, one
            #   save later. Copies placed into such a folder keep their
            #   collision suffixes and it is never scan-skipped; both
            #   are the price of refusing to manage a tree we do not
            #   own. Best-effort.
            stamp = owned or not media_root.is_dir()
            try:
                media_root.mkdir(parents=True, exist_ok=True)
                if stamp:
                    (media_root / OUTPUT_DIR_MARKER).touch(exist_ok=True)
            except OSError as e:
                logger.warning(
                    f"Could not write output marker in {media_root}: {e}"
                )

        # Which modules actually fire on this run.
        active_modules: list[str] = []
        if payload.get("separate_folders"):
            active_modules.append("separate_folders")
        if draw_bboxes or anonymise:
            active_modules.append("annotated_copies")
        if payload.get("recognition_json"):
            active_modules.append("recognition_json")
        if payload.get("csv"):
            active_modules.append("csv")
        if payload.get("tsv"):
            active_modules.append("tsv")
        if payload.get("xlsx"):
            active_modules.append("xlsx")
        # Run-info manifest (addaxai-run-info.txt). Controlled by the Save
        # step's "Run details" checkbox.
        #
        # The default is for a job queued by a build from before
        # 2026-08-21, whose payload carries no such key. Until then it was
        # the only branch that ever ran: the router dropped the flag, so
        # every run took the default and the checkbox did nothing. Read
        # `SaveOutputsRequest.run_readme` for the rest of that story. The
        # default stays because it is still the honest answer for a
        # payload that predates the field, not because anything current
        # relies on it.
        if payload.get("run_readme", True):
            active_modules.append("run_readme")

        # Sort to match _MODULE_ORDER so the UI checklist sees a
        # consistent sequence regardless of dict-iteration quirks.
        active_modules.sort(key=lambda m: _MODULE_ORDER.index(m))
        total_modules = len(active_modules)

        # Resolve the per-call exclusion list once. The export
        # modules want a list of label name strings (not UUIDs); see
        # the folder_runs router for the rationale.
        from app.models import File

        # The label filter scopes the MEDIA outputs only (separate /
        # visualise / anonymise). Data exports (CSV / XLSX / recognition
        # JSON) always include every label.
        raw_excluded = payload.get("excluded_label_ids") or []
        excluded_frozen = (
            frozenset(raw_excluded) if raw_excluded else None
        )

        job_crud.update_job_status(db, job_id, "running")
        await _emit_module_event(
            job_id,
            module=None,
            module_index=0,
            total_modules=total_modules,
            active_modules=active_modules,
            status=progress_text("save.start", "Starting"),
        )

        # Count source files once up front so the completion screen can
        # show a single "N source files processed" tally without
        # double-counting multi-placement inflation in any per-module
        # number.
        source_file_count = db.scalar(
            select(func.count(File.id))
            .join(Deployment, File.deployment_id == Deployment.id)
            .where(Deployment.project_id == project.id)
            .where(*scope.file_clauses())
        ) or 0

        result_payload: dict[str, Any] = {
            "output_dir": str(output_root),
            "source_file_count": int(source_file_count),
        }

        for idx, module in enumerate(active_modules):
            _check_cancelled(job_id)
            label = _MODULE_LABELS.get(module, module)
            await _emit_module_event(
                job_id,
                module=module,
                module_index=idx,
                total_modules=total_modules,
                active_modules=active_modules,
                status=label,
            )

            # The two file-heavy modules copy / re-encode every file, so
            # give them a per-file callback that streams "N / M" + ETA to
            # the UI. The quick single-file writers (JSON / CSV / README)
            # don't need one; their checklist tick is feedback enough.
            file_cb = None
            if module in ("separate_folders", "annotated_copies"):
                file_cb = _make_file_progress_cb(
                    job_id,
                    loop,
                    module=module,
                    module_index=idx,
                    total_modules=total_modules,
                    active_modules=active_modules,
                )

            def _run(m: str = module, cb=file_cb) -> dict[str, Any]:
                if m == "separate_folders":
                    return separate_into_folders(
                        db,
                        project.id,
                        ctx,
                        media_threshold=media_threshold,
                        group_by=payload.get(
                            "separate_group_by", "flat"
                        ),
                        include_empty=bool(
                            payload.get("include_empty", False)
                        ),
                        excluded_label_ids=excluded_frozen,
                        name_mode=payload.get("name_mode", "common"),
                        group_sequences=bool(
                            payload.get("group_sequences", True)
                        ),
                        species_last=bool(
                            payload.get("separate_species_last", False)
                        ),
                        # When annotated_copies also runs it re-encodes /
                        # copies the bytes straight to these destinations,
                        # so writing them here first would just be
                        # overwritten. Defer the physical write to it
                        # (video containers are copied here regardless).
                        place_files=not (draw_bboxes or anonymise),
                        # Blur is the one case a video is written as a
                        # still only: a blurred frame beside the unblurred
                        # clip would be no anonymisation at all.
                        videos_as_stills=anonymise,
                        progress_cb=cb,
                        scope=scope,
                        deployment_folder_in_path=deployment_folder_in_path,
                    ).to_dict()
                if m == "annotated_copies":
                    return write_annotated_copies(
                        db,
                        project.id,
                        ctx,
                        media_threshold=media_threshold,
                        draw_bboxes=draw_bboxes,
                        anonymise=anonymise,
                        excluded_label_ids=excluded_frozen,
                        name_mode=payload.get("name_mode", "common"),
                        # Separation deferred its writes to us, so we own
                        # every placed file (annotated, or plain-copied when
                        # a file has no visible effect).
                        copy_unchanged=bool(
                            payload.get("separate_folders")
                        ),
                        progress_cb=cb,
                        scope=scope,
                    ).to_dict()
                if m == "recognition_json":
                    # A folder run is one deployment by construction;
                    # `one()` holds that rather than picking a first.
                    deployment = (
                        db.query(Deployment)
                        .filter(Deployment.project_id == project.id)
                        .one()
                    )
                    return write_recognition_json(
                        db,
                        project.id,
                        output_root,
                        deployment_id=deployment.id,
                        check_cancelled=partial(_check_cancelled, job_id),
                    ).to_dict()
                # The module id is the file format.
                if m in ("csv", "tsv"):
                    return write_tables_csv(
                        db,
                        project.id,
                        output_root,
                        include_frames=bool(payload.get("include_frames")),
                        file_format=m,
                        check_cancelled=partial(_check_cancelled, job_id),
                    ).to_dict()
                if m == "xlsx":
                    return write_tables_xlsx(
                        db,
                        project.id,
                        output_root,
                        include_frames=bool(payload.get("include_frames")),
                        check_cancelled=partial(_check_cancelled, job_id),
                    ).to_dict()
                if m == "run_readme":
                    return write_run_readme(
                        db,
                        project.id,
                        output_root,
                        media_threshold=media_threshold,
                    ).to_dict()
                raise ValueError(f"Unknown module: {m}")

            # Start/done lines with elapsed time and process RSS. These
            # are the only trace left when a module kills the process
            # (Wayne's 2026-08 report: three deaths in this loop with
            # nothing in the log naming the module or the memory curve).
            logger.info(
                f"save_outputs: module={module} start rss_mb={_rss_for_log()}"
            )
            module_started = time.monotonic()
            module_result = await loop.run_in_executor(None, _run)
            logger.info(
                f"save_outputs: module={module} done "
                f"elapsed_s={time.monotonic() - module_started:.1f} "
                f"rss_mb={_rss_for_log()}"
            )
            result_payload[module] = module_result

        # Persist the full result on the job so the UI can pull it
        # later if the WebSocket dropped before the complete event.
        refreshed = job_crud.get_job(db, job_id)
        if refreshed is not None:
            refreshed.result = result_payload
            db.commit()

        await _emit_module_event(
            job_id,
            module=None,
            module_index=total_modules,
            total_modules=total_modules,
            active_modules=active_modules,
            status=progress_text("save.done", "Done"),
        )
        job_crud.update_job_status(db, job_id, "completed")
        await ws_manager.send_complete(
            job_id=job_id,
            success=True,
            message=progress_text("save.complete", "Save outputs complete"),
            data=result_payload,
        )
        logger.info(
            f"folder_run_save_outputs job {job_id} done: "
            f"modules={active_modules}"
        )

    except JobCancelledError:
        logger.info(f"folder_run_save_outputs job {job_id} cancelled")
        job_crud.update_job_status(db, job_id, "cancelled")
        await ws_manager.send_cancelled(
            job_id, progress_text("save.cancelled", "Save cancelled by user")
        )
    except Exception as e:
        logger.exception(
            f"folder_run_save_outputs job {job_id} failed: {e}"
        )
        job_crud.fail_job(db, job_id, str(e))
        await ws_manager.send_error(job_id, str(e))
    finally:
        clear_cancel(job_id)
        db.close()


async def _emit_module_event(
    job_id: str,
    *,
    module: str | None,
    module_index: int,
    total_modules: int,
    active_modules: list[str],
    status: str,
) -> None:
    """Send a progress message that the frontend's JobProgressModal
    turns into per-module checklist state.

    The ``data`` dict carries:
    - ``current_module``: id of the module currently running, or None
      at the start / end of the job
    - ``modules``: ordered list of module ids so the UI can render
      the full checklist
    - ``module_index``: how many modules have completed so far
    """
    progress = (
        module_index / total_modules if total_modules > 0 else 0.0
    )
    # No "(idx / total)" suffix: it read like a file count but was a stage
    # count. The checklist already shows stage progress; the per-file
    # callback owns the "N / M files" line for the heavy stages.
    await ws_manager.send_progress(
        job_id,
        status,
        progress,
        data={
            "current_module": module,
            "module_index": module_index,
            "total_modules": total_modules,
            "modules": active_modules,
        },
    )


def _make_file_progress_cb(
    job_id: str,
    loop: asyncio.AbstractEventLoop,
    *,
    module: str,
    module_index: int,
    total_modules: int,
    active_modules: list[str],
) -> Callable[[int, int], None]:
    """Per-file progress relay for one heavy module.

    The module runs in an executor thread and calls this synchronously
    per file. It throttles (at most every ~1% and every 250ms, always
    the final tick) and schedules the async WebSocket send back on the
    event loop via ``run_coroutine_threadsafe``. The overall bar fraction
    blends completed stages with the fraction of the current stage's
    files, so it advances *within* a long stage instead of only between
    stages.
    """
    label = _MODULE_LABELS.get(module, module)
    state = {"done": -1, "t": 0.0}

    def cb(done: int, total: int) -> None:
        # Both file-copying modules call this at the top of every
        # iteration, so this is also where a cancel lands mid-module.
        # The error unwinds through the module, out of the executor
        # and into the job's own `except JobCancelledError`.
        if is_cancel_requested(job_id):
            raise JobCancelledError()
        now = time.monotonic()
        step = max(1, total // 100)
        is_last = done >= total
        if (
            not is_last
            and done - state["done"] < step
            and now - state["t"] < 0.25
        ):
            return
        state["done"] = done
        state["t"] = now

        file_frac = done / total if total > 0 else 1.0
        overall = (
            (module_index + file_frac) / total_modules
            if total_modules > 0
            else 0.0
        )

        coro = ws_manager.send_progress(
            job_id,
            progress_text(
                "save.count",
                "{part} ({done:,} / {total:,})",
                part=label,
                done=done,
                total=total,
            ),
            overall,
            # Within-module fraction. The save modal's bar renders this
            # one, so it matches the "(N / M)" text beside it instead of
            # sitting near zero while the first (and longest) module
            # walks its files.
            phase_progress=file_frac,
            data={
                "current_module": module,
                "module_index": module_index,
                "total_modules": total_modules,
                "modules": active_modules,
                "file_index": done,
                "file_total": total,
            },
        )
        asyncio.run_coroutine_threadsafe(coro, loop)

    return cb

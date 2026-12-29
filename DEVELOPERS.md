# Developer Documentation

## Runbooks (skills)

Recurring, gotcha-heavy jobs (adding a classifier to the zoo, building its
taxonomy.csv, running the `test_models.py` harness, publishing a release) are
Claude Code skills under `.claude/skills/` on Peter's machine. That folder is
gitignored, so a clone does not carry them. The sections below are the
reference material those skills point at, and they are the source of truth for
anyone working without them.

## After cloning

Activate the commit-msg hook that strips auto-generated co-author lines:

```bash
git config core.hooksPath .githooks
```

This only needs to be run once per clone.

## Running locally

Two processes: the backend on port 8000 and the front end on port 5173. You work in a browser at http://localhost:5173. Electron is only the shell around this, and it is not needed for most work.

**Use your own data folder.** By default the backend reads and writes `~/AddaxAI`, the same folder as an installed AddaxAI. Point it at another folder so development never touches real projects. The path must be absolute.

**Backend** (Python 3.11 or newer):

```bash
cd backend
python3 -m venv venv
venv/bin/pip install -r requirements.txt
ADDAXAI_USER_DATA_DIR=/path/to/addaxai-dev venv/bin/python -m uvicorn app.main:app --reload
```

On Windows the interpreter is `venv\Scripts\python`, and the variable is set with `set` or `$env:` first.

**Front end** (Node 22 or newer), in a second terminal:

```bash
cd frontend
npm ci
npm run dev
```

The dev server passes `/api`, `/health` and `/ws` on to the backend. Ports are fixed: if 5173 or 8000 is taken the start fails. Set `ADDAXAI_FRONTEND_PORT` and `ADDAXAI_BACKEND_PORT` in `frontend/.env.local` to run on other ports, and start the backend with the same port: `--port 8001` on the uvicorn line.

**First start.** An empty data folder opens the setup page, which downloads the analysis environment and the models you pick. This takes a while and needs a few GB of disk space. Without it you can browse the app but not analyse anything.

**Something to analyse.** Any folder of camera trap photos works. The [ENA24 dataset](https://lila.science/datasets/ena24detection/) is public and is what the screenshots in the docs use.

Two things to know:

- `--reload` restarts the backend whenever a Python file is saved. That kills a running analysis.
- An active conda environment wins over `venv/bin/activate` without saying so. Call `venv/bin/python` by its full path, as above.

## Logging & Debugging

**Log files:** All logs (backend + frontend) are written to `~/AddaxAI/logs/backend.log`

**Watch logs in real-time:**
```bash
tail -f ~/AddaxAI/logs/backend.log
```

**Add logging in code:**
```python
# Backend (Python)
from app.core.logging_config import get_logger
logger = get_logger(__name__)
logger.info("Operation completed")
logger.error("Something failed", exc_info=True)  # Include stack trace
```

```typescript
// Frontend (TypeScript)
import { logger } from "@/lib/logger";
logger.info("User clicked button", { buttonId: "create-project" });
logger.error("API call failed", { endpoint: "/api/projects", error: err.message });
```

**A native crash in an ML subprocess leaves its Python stack in the log.** Every env-python spawn goes through `clean_python_env()` (`app/utils/subprocess_env.py`), which sets `PYTHONFAULTHANDLER=1` and `PYTHONUNBUFFERED=1`. On an access violation or segfault the child prints `Fatal Python error` plus the stack of every thread to stderr, which the spawn sites merge into the pipe, so the `MegaDetector:` lines name the call that was running (image load, model load, forward pass) instead of only the exit code. That was the whole record of a user's crash on 2026-10-11 (`MegaDetector failed with return code 3221225477`, five runs, nothing else). Unbuffered output keeps the prints from just before the crash from being discarded with the process. One caveat on Windows: the handler also reports first-chance access violations that a library then handles itself, so a `Windows fatal exception` line in a run that went on to succeed is noise. Read it only from a run that died. The diagnostics bundle's `system.json` carries `cpu_name` and `memory_total_bytes` (`app/utils/machine_info.py`) for the same reason: whether the model fits and whether the CPU is too old are the first two questions on such a report.

**Slow requests and startup steps are timed.** A request that takes at least `ADDAXAI_SLOW_REQUEST_SECONDS` (1 s by default) leaves one line, `Slow request: GET /api/projects/<id>/labels/progress 200 4.21s` (`slow_request_middleware` in `app/main.py`). It logs the path, never the query string, because some query strings carry absolute folder paths and the log goes into diagnostics bundles. For a streamed response the time runs to the headers, which is how long the UI waits. Each startup step logs `<step> took 12.3s` (backups, `init_db`, the job reconcile, each background task) and a last `Startup took Xs`. `ANALYZE` logs its own duration inside `refresh_query_statistics`, so it shows up after every job too. All of it goes through `log_duration` in `app/core/logging_config.py`. Set the threshold to 0 to log every request, which is how speed is measured.

**Log retention:** Automatic rotation at 33MB per file, keeps 3 backups (100MB total, ~7 days). The root logger sits at DEBUG for the beta, and that week only holds if the chatty third-party loggers stay pinned in `setup_logging`: SQLAlchemy at WARNING (one line per query stalled the server) and Pillow at INFO (one line per EXIF tag per image was 87% of a tester's log and rolled the file over in a day). Pin a new firehose there rather than lowering the root.

## Numbers from a user's database

When a user reports that the app is slow with a large database, send them `backend/scripts/addaxai-db-stats.py`. It only reads, and writes `addaxai-db-stats.txt` next to itself with numbers only: rows per table, `sqlite_stat1`, files and detections per numbered deployment, the share of boxes at 0.2 or more, embedding dimensions and the size of every table and index. No paths, no names, no species. On Windows the user runs it with one line:

```
"%USERPROFILE%\AddaxAI\envs\env-addaxai-base\python.exe" "%USERPROFILE%\Downloads\addaxai-db-stats\addaxai-db-stats.py"
```

It runs on the `env-addaxai-base` interpreter on purpose. The SQLite inside the packaged backend (3.45.1) is built without `dbstat`, so the table sizes would fail there.

To reproduce such a database locally, `backend/scripts/seed_large_image_database.py` builds about 1M photos in the shape of a real report, and `seed_large_video_project.py` builds a large video project for export tests. Both refuse to write anywhere but a throwaway `ADDAXAI_USER_DATA_DIR` (`scripts/_seed_sandbox.py`).

## Database migrations

Schema changes ship as Alembic migrations under `backend/alembic/versions/`. The app runs `alembic upgrade head` automatically on every startup (`init_db()` in `backend/app/db/base.py`), so users never run migrations by hand.

**Adding a migration:**

```bash
cd backend
source venv/bin/activate
PYTHONPATH=. alembic revision --autogenerate -m "short description"
```

Review the generated file before committing. Autogenerate is helpful but imperfect: it misses index renames, check constraints, and server-default changes. Edit the upgrade/downgrade bodies if needed.

**Shipped migrations are immutable.** Once a migration has shipped, never edit it or change the schema it created. Make a new migration instead. This is the one rule Alembic depends on: `upgrade head` is only reliable when every DB started at a known revision and ran the official chain forward, in order. Editing a shipped migration (or editing a model without a matching migration) makes the live schema disagree with what the recorded revision claims, and that drift is what caused the repeated startup crashes on beta-tester DBs. `test_upgrade_from_base_matches_models` in `tests/db/test_migrations.py` is the CI guard: it runs the whole chain from base and asserts `schema_problems()` is empty, so a migration that drifts from the models fails the build.

**A migration that touches rows needs a test in `tests/db/test_migration_data.py`.** The CI guard above runs the chain against an *empty* database, so every `UPDATE` and `DELETE` in it matches zero rows and its correctness is never exercised. That is the one remaining way to lose data silently: a wrong data migration leaves the schema matching the models perfectly, so the startup check waves it through, and the only symptom is a user whose verification work is quietly wrong. The recipe is four steps and there are six worked examples in that file:

```python
def test_<revision>_<what it should do>(engine):
    upgrade_to("<the revision before yours>")   # the input schema
    ...insert_row(conn, ...)...                 # the data shape it handles
    upgrade_to("<your revision>")               # one step
    ...assert what the rows became...
```

Use raw SQL via `insert_row` from `tests/db/conftest.py`, never the ORM factories in `tests/conftest.py`: those describe the schema at head, and these tests write into the schema as it was. `insert_row` fills in every required column you do not name, so a test mentions only the columns it cares about.

Nothing detects for you whether your migration needs one of these. That is deliberate: telling "does this touch rows" from the source means a regex over migration text, and a guard that silently false-negatives is worse than none because it converts "I should think about this" into "CI would have caught it".

**Prove the test can fail.** Break the migration on purpose and watch the test go red before you commit it. A data test that passes against a broken migration is the same trap as the idempotency test described below.

**`alembic_version` is ground truth.** The app does not try to work out what revision a schema is "really" at. It runs `alembic upgrade head` and then checks the result against `Base.metadata`. An earlier design did guess, by introspecting marker columns listed in a hand-maintained fingerprint table, and when the guess disagreed with the stamp it re-stamped the DB backwards and replayed the chain. Guessing cannot work in general (drops, renames and data backfills leave no trace), it needed a new bookkeeping row per migration forever, and the replay re-ran one-time data migrations over data that had already moved on. That destroyed user verification work on 2026-05-27. **Never reintroduce automatic replay.** A DB we cannot trust gets handed back to its owner with an error they can act on, not silently rewritten.

**Four rules in `init_db()`:**

1. Empty DB: `alembic upgrade head` builds the whole schema from base.
2. User tables but no `alembic_version` row: refused. Alembic has run on every launch since 2026-05-08 (`78dc9d9c`, which replaced `Base.metadata.create_all` plus a hand-rolled column patcher), so such a DB is from an early beta. This is also what catches the issue #11 shape (Arky's Linux install), which used to be stamped at the initial revision and then died mid-chain with `KeyError: 'captured_at_local'`.
3. A stamped revision that is not on disk, or more than one version row: refused. Alembic raises `CommandError` while resolving the chain, before running anything, and `ensure_upgradable` rejects an ambiguous version table up front rather than letting `get_current_revision` read whichever row SQLite returned first.
4. After upgrading, `schema_problems()` must be empty. Anything missing means the stamp lied, so we stop.

Every refusal raises `SchemaError`, whose message is written for the end user. The lifespan writes it to `~/AddaxAI/.startup-error.txt` and the Electron error page shows it verbatim with **Restore from backup** and **Delete database and start fresh** buttons, because the backend exits before the API or the frontend exist and the in-app dialogs are unreachable at that moment. Those buttons write the same `.restore-on-next-launch` / `.wipe-db-on-next-launch` markers the in-app flows use, so there is one recovery mechanism, not two. Electron deletes the error file just before every spawn, so a message there always belongs to the current launch.

**A slow migration is not a failure.** `waitForBackend` waits on a live backend indefinitely; the only failure is the process dying. After `BACKEND_SLOW_NOTICE_MS` (60s, `ADDAXAI_SLOW_NOTICE_MS` to override) the splash is replaced by a "Still working" page with Open logs and Quit, and **no Retry**. That omission is the point. A backend part-way through a migration has not finished its lifespan, so it does not answer `/health` and looks identical to a wedged one. The old three-minute deadline sent the user to the error page, and its Retry re-entered `ensureBackend`, which probed `/health`, saw nothing, concluded the port was free, and spawned a *second* backend running `alembic upgrade head` against the same SQLite file, orphaning the first. The bigger the database, the likelier that was. The trade made here is that a genuinely wedged backend now waits forever rather than erroring, which is the right side to be wrong on when the two cannot be told apart and Quit is one click away.

**The chain is not replay-safe, and does not need to be.** The forward path runs each migration exactly once against the input it expects. A DB whose stamp is legitimately behind (a restored older backup) replays forward, which is that same once-each path, not a re-run. Nothing replays a migration over its own output: stamp an at-head DB back to base and upgrade and it dies immediately on `table audit_log already exists`. Making that work would mean guarding all 24 shipped migrations including the initial `CREATE TABLE`s, for no benefit. **Do not write a test asserting the chain is idempotent.** There was one; it re-ran zero migrations, because alembic no-ops at head, so it was green and asserted nothing.

**Guard DDL anyway in new migrations.** It costs nothing at authoring time and it pays off on a drifted DB, where it turns a mid-chain crash into the clean `SchemaError` refusal with the recovery buttons. `d4e5f6a7b8c9` is the worked example. Bare `op.batch_alter_table(...).alter_column(...)` throws `KeyError` on SQLite when the reflected table lacks the column. The older migrations do not all do this and are not being retrofitted.

**What `schema_problems()` compares.** Alembic's own `compare_metadata`, filtered to the additive operations, plus a hand-rolled walk over foreign key `ON DELETE` actions. One rule: anything the models declare that the DB lacks. That covers missing tables, columns, indexes and named unique constraints. It deliberately ignores the `remove_*` ops (a half-applied `DROP COLUMN` is harmless) and the `modify_*` ops (nullability, column types, server defaults), where SQLite's loose typing makes a false alarm likelier than the skipped migration it would catch, and a false alarm here refuses a healthy user's launch. The foreign key walk exists because `compare_metadata` reports no FK diffs at all, and a lost `ON DELETE CASCADE` is the one way this design can orphan or lose rows (see "Deleting analysis data").

**Migrations run with foreign keys off.** `alembic/env.py` sets `PRAGMA foreign_keys=OFF` on the migration connection, as alembic's SQLite batch mode requires. `set_sqlite_pragma` in `db/base.py` turns them on for every engine, alembic's included, and batch mode rebuilds a table with CREATE, copy, `DROP TABLE`, RENAME. With foreign keys on, `DROP TABLE` runs an implicit `DELETE FROM` first and every `ON DELETE CASCADE` fires: rebuilding `projects` emptied sites, deployments, files and detections in the test that found this (2026-08-27). Two consequences. A batch rebuild of a parent table is safe now and was not before, so treat any pre-June-2026 database with care. And a `DELETE` inside a migration no longer cascades: a data migration that removes parent rows must delete the children itself. `f2a3b4c5d6e7` shipped relying on the cascade and leaves orphan `detection_embeddings` behind on such old databases; harmless (every join ignores them), recorded in `_ORPHANS_KNOWN` in the test below, and not worth a cleanup migration until someone actually upgrades from that far back.

**Every migration is run on a database with a row in every table.** `tests/db/test_migration_keeps_rows.py` stands the database up at the revision before each migration, seeds one row per table with the foreign keys wired, runs that one step and asserts no table lost a row and SQLite's `integrity_check` and `foreign_key_check` are clean. It needs no backups, so it runs in CI. A migration that deletes or adds rows on purpose gets an entry in `ROWS_CHANGED_ON_PURPOSE` in `app/db/migration_check.py`, together with its test in `test_migration_data.py`; the CI test and the backups script both read it. `backend/scripts/check_migration_on_backups.py` does the same on copies of every backup in `~/AddaxAI/backups/`, real rows included; run it before releasing a migration on a machine that has backups. Both share `app/db/migration_check.py`.

**SQLite 3.45 reports a false NULL after `ADD COLUMN <x> REAL NOT NULL DEFAULT`.** The rows are not rewritten by the add, the default is filled in on read, and every version reads the value back fine; but `integrity_check` in 3.45.x (the CI runner, and the frozen macOS and Windows builds) says `NULL value in <table>.<x>` until each row is rewritten by an UPDATE. Integer, text and boolean defaults are not affected, and 3.46 fixed it. `c5d6e7f8a9b0` is the one shipped case; it is harmless because `e7f8a9b0c1d2` drops a column right after, which rewrites every projects row, and every release ships both. The test lists it in `_INTEGRITY_FALSE_POSITIVE`. The trap that stays open: a future float column with no row rewrite behind it would make `validate_backup` refuse to restore a backup on the shipped build. Add such a column as nullable, or follow it with an `UPDATE`.

**Helpers** (in `backend/app/db/migrations.py`): `SchemaError`, `ensure_upgradable(engine)`, `schema_problems(engine)`, `get_current_revision(engine)`, `get_head_revision()`, `needs_upgrade(engine)`, `upgrade_to_head()`. All alembic imports are local to the function bodies so the module is cheap to import.

**Dropping a column on SQLite: use raw DDL, not batch mode.** Alembic's `op.batch_alter_table(...) as batch: batch.drop_column(...)` is the textbook pattern but it builds its starting-point table from `target_metadata` (the SQLAlchemy models). When you remove the column from the model in the same commit as the migration (the natural workflow), the metadata no longer has the column and the batch flush dies with `KeyError`. `copy_from=sa.Table(name, sa.MetaData(), autoload_with=op.get_bind())` is the documented escape hatch but does not reliably pick up the column on every live DB. Since SQLite 3.35+ (Python 3.13 ships with 3.51) supports native `ALTER TABLE DROP COLUMN`, just write the DDL directly.

**Always guard column drops with a presence check.** A blind `DROP COLUMN` on a DB that is stamped past the add-column migration but never actually got the column will crash startup, and a DB whose stamp is behind replays the chain forward as a matter of routine. Skip the DDL when the column isn't there, since the end state matches what the migration was trying to achieve:

```python
import sqlalchemy as sa
from alembic import op

def _projects_columns(bind) -> set[str]:
    return {c["name"] for c in sa.inspect(bind).get_columns("projects")}

def upgrade() -> None:
    bind = op.get_bind()
    if "observations_max_detections" in _projects_columns(bind):
        op.execute(
            "ALTER TABLE projects DROP COLUMN observations_max_detections"
        )

def downgrade() -> None:
    bind = op.get_bind()
    if "observations_max_detections" not in _projects_columns(bind):
        op.execute(
            "ALTER TABLE projects "
            "ADD COLUMN observations_max_detections INTEGER NOT NULL DEFAULT 20000"
        )
```

One line of DDL, no reflection gymnastics, no batch-mode failure mode, idempotent against drifted DBs. Add-column never needed batch (`op.add_column` works directly). Batch mode is still the right call for type changes and nullability tweaks, which do not have a native single-statement DDL on SQLite.

## Deleting analysis data

Deleting a project, deleting a folder run, re-running a folder run and deleting a deployment all end in the same place: `purge_deployment_data()` followed by one `db.delete(<parent>)`, which together have to remove every file, detection, embedding, sequence and observation underneath it. On a large run that is millions of rows, so how it is done matters.

**Deleting deployments checks for running work first.** The single and the bulk delete both go through `find_active_work()` (shared with the split) and refuse with a 409, before anything is removed, while an analysis is queued or running for one of the deployments or an analysis, reprocessing, embedding or distance job runs in its project. The reprocess replace (`replace_deployment_id` in `POST /api/deployment-queue`) skips that check on purpose: the user is starting that folder over, so it deletes the deployment right before queueing its new analysis, with `_require_replaceable()` checking only that the id is this folder's deployment and the site exists. Starting the queue (`/process`) still refuses while another job runs.

**The database owns the cascade, not the ORM.** Every parent/child foreign key declares `ON DELETE CASCADE`, `PRAGMA foreign_keys=ON` is set on every connection (`db/base.py`), and every `cascade="all, delete-orphan"` relationship sets `passive_deletes=True`. SQLAlchemy therefore emits one `DELETE` for the parent and lets SQLite do the rest in C.

**The rule, with no exceptions:**

> every relationship with `delete-orphan` whose child foreign key declares `ON DELETE CASCADE` sets `passive_deletes=True`

`tests/models/test_cascade_config.py` enforces it. Use `True`, never `"all"` (that one is rejected in combination with `delete-orphan`).

Without it, SQLAlchemy loads every child row into memory as a Python object before deleting it, one lazy SELECT at a time. Deleting a 50,000-file run emitted 277,014 statements and peaked at 1.5 GB of RAM.

**The child column of every foreign key leads an index.** It does not need an index of its own: SQLite uses the leftmost column of a longer index for the lookup, so `files.deployment_id` is served by `idx_files_deployment_path` and `sequence_files.sequence_id` by the primary key. Two single-column copies were dropped on 2026-11-22 after checking the cascade bytecode on 3.45 (migration `b9c3d5e7f9a1`). A third, `idx_detection_embeddings_detection`, was dropped with them and restored two days later (`c4e6a8b0d2f3`): the sort worker's SQLite (3.54) needs it to load the similarity sort without scanning and sorting every embedding. An index that looks like a duplicate can still steer a plan, so time the sort worker before dropping one. When a parent row is deleted, SQLite has to find the rows referencing it. With no index on the child column that is a full table scan **per deleted parent row**. `sequence_observations.max_n_file_id` (`ON DELETE SET NULL` to `files`) was unindexed, so deleting a 50,000-file run scanned the whole observations table 50,000 times: 8 minutes on a fast Mac, hours on a beta tester's laptop. The same shape applies to `NO ACTION` foreign keys, where SQLite still has to prove no child references the row.

These indexes exist for constraint enforcement, not for queries, so they look unused when you grep for them. Do not remove one unless another index leads with the same column. `test_upgrade_from_base_matches_models` in `tests/db/test_migrations.py` is the guard: it runs the chain from base and asserts `schema_problems()` is empty, which covers missing tables, columns, indexes, named unique constraints and foreign key `ON DELETE` actions in one assertion.

**That guard is one-directional, on purpose.** `schema_problems()` reports only what the models declare and the database lacks (`_ADDITIVE_OPS`). So it catches "added an index to the model, forgot the migration", which is the mistake people actually make, and it stays quiet about an index the migrations create that no model declares. Verified by removing each half in turn: the forgotten migration fails with `missing index <name> on <table>`, the extra live index passes. If you need a query index gone, remove it from both sides or it silently survives.

Also index the columns a hot query filters on, not only foreign keys. `files.file_path` was unindexed while ingest looked every file up by `(file_path, deployment_id)` before inserting it, so the planner fell back to `idx_files_deployment`, which has no selectivity when a whole library sits in one deployment. File N scanned N rows and a 1M-image ingest spent ~11 hours on lookups alone. `idx_files_deployment_path` (migration `7a8b9c0d1e2f`) makes it a single seek.

**Consequences to know about:**

- After a passive delete, child objects already in the session are stale until the session is expired. Every call site commits immediately (`expire_on_commit` is on), so app code never sees this, but a test that does `db.delete(parent); db.flush()` and then `db.get(Child, id)` will get the cached object back. Query the database instead.
- Already-loaded collections still cascade in Python. `passive_deletes` suppresses *loading*, never cascading of what is loaded.
- A missing `ON DELETE CASCADE` fails loudly with `FOREIGN KEY constraint failed`, not silently with orphan rows, because the child foreign keys are `NOT NULL`.

**Reprocessing a folder is one request, and it checks before it deletes.** "Reprocess folder" on the Process page sends the queue POST with `replace_deployment_id`. `create_queue_entry` (`routers/deployment_queue.py`) runs every check that can refuse the new entry (the paired camera layout, the folder, the site, and that the id is this folder's deployment in this project) and only then deletes the deployment and queues the folder. It used to be two requests from the front end, delete first, so a refused entry cost the user the verified results and gave no new run. A check added to that route belongs above the delete.

**Timing.** `POST /api/folder-runs/{id}/rerun` and `_delete_deployment_artifacts` both log elapsed seconds. The on-disk `.addaxai` cleanup stays inside the request and is unbounded on a slow external drive, so when a delete is reported as slow, those two lines are what tell you whether it was the database or the disk.

### Empty the leaves first

`purge_deployment_data()` in `crud/deployment.py` deletes the child tables in bulk, bottom up, before anything deletes the parent. It runs **ahead of** the cascade, never instead of it: every foreign key still declares `ON DELETE CASCADE` and still enforces it, so a child table missing from its list is removed anyway when its parent goes. Forgetting to add one costs a slower delete, never a wrong one.

The reason is the same one that makes the missing-index case above so expensive. SQLite runs a foreign key action program for every row it deletes, at every level. Emptying `detection_embeddings` first means the 800,000 `detections` deletes that follow find nothing to cascade to, and so on up the chain. Measured on a project of 400,000 files, 800,000 detections and 400,000 embeddings, against the SQLite the packaged build carries:

| | |
|---|---|
| 124 s | one `DELETE FROM projects`, cascade does everything (two runs: 124 s, 119 s) |
| 39 s | leaves first, then the parent |
| 41 s | end to end through `DELETE /api/projects/{id}`, including the on-disk cleanup |

Same end state, checked table by table against a plain cascade of the same data, with `PRAGMA foreign_key_check` clean.

Three things this must keep doing, all pinned in `tests/api/test_delete_cascade.py`:

- **Bulk statements, never per-row ORM deletes.** That is what the 1.5 GB incident above was.
- **A SELECT of ids, not a list of ids.** `purge_deployment_data` takes `select(Deployment.id).where(...)` so the whole teardown stays in the database and nothing lands in the session.
- **The order.** Reverse it and every parent delete pays the foreign key action for children that are still there, which is the slow case this exists to avoid. Nothing else would catch a reordering, because the end state is identical either way, so `test_purge_empties_the_leaves_before_their_parents` asserts it directly.

**The endpoint reads `Deployment.folder_path`, not `Deployment`.** It needs the paths for the on-disk cleanup, and loading the entities instead would put every deployment in the session, at which point `db.delete(project)` cascades to them in Python, one `DELETE` each, which is the thing `passive_deletes=True` exists to prevent.

**The on-disk cleanup is best-effort, in every path.** By the time it runs the rows are committed, so an OS error there cannot be reported as a failed delete without lying. Every caller goes through `_delete_deployment_artifacts`, which logs and swallows. The project endpoint used to have its own inline `shutil.rmtree` instead, and a `.addaxai` folder on a disconnected external drive answered `500 Internal Server Error` for a project that was already gone, then skipped the cleanup for every remaining deployment. Camera trap folders live on external drives, so that is the ordinary case. Pinned by `test_a_folder_that_cannot_be_cleaned_does_not_fail_the_delete`.

**A percentage is not available, and that is a design consequence.** The teardown is one transaction and nothing is visible outside it until it commits, so no polling can watch it progress. The per-stage row counts `purge_deployment_data` returns are the only real numbers there are; they go to the log today. If a progress display is ever wanted, those are what it would have to show, over a websocket from inside the transaction. The dialog instead shows the scale up front and a running clock, which answers "is it stuck" without inventing a number.

### Never run a bare `ANALYZE`

Call `refresh_query_statistics()` from `db/base.py` instead. It runs `ANALYZE` and then deletes two rows from `sqlite_stat1`, the ones for `idx_files_source_video` and `idx_detections_track`. Without the first a project delete does not finish; without the second every verify scans every box (below).

**When it runs.** After every analysis, embedding, postprocessing and package import job, and at launch only when a migration ran or `sqlite_stat1` is empty. `ANALYZE` reads the whole database: 34 s on a 4.6 GB one, which used to hold up every launch for statistics that had not changed. A launch without one still deletes the rows of `_UNUSABLE_STAT_INDEXES` (`idx_files_source_video`, `idx_detections_track`), which is free and catches one an older version left behind. When a job dies before its closing `ANALYZE`, the statistics stay as they were until the next job finishes. That gives a slower plan at worst, never a wrong result.

`files.source_video_id` is the schema's only self-referencing foreign key: a frame row points at the video it was extracted from, `ON DELETE CASCADE`. So SQLite consults `idx_files_source_video` once for every `files` row it deletes. `ANALYZE` writes a statistic for that index like every other, and because the column is NULL on every file that is not a video frame, the statistic reads `"382293 382293"`: any value matches the whole table. SQLite 3.45 believes it and stops using the index. The per-row cascade lookup becomes `Rewind`, a full scan of all 380,000 index entries, once per deleted row.

That is what the VDBE program shows, on the same database, for `DELETE FROM files WHERE id = ?`:

```
3.45.1   OpenRead idx_files_source_video ; Rewind   <- full scan
3.50.4   OpenRead idx_files_source_video ; SeekGE   <- one seek
```

Measured on a 294 MB database holding 382,293 files, deleting a project of 369,298 of them:

| | |
|---|---|
| 5.73 ms per file | with 52,230 files in the table |
| ~65 ms per file | with 382,293 files in the table |
| ~6.5 hours | extrapolated for the whole project |
| **4.1 s** | same SQLite, same database, statistic dropped |

Three things have to line up and all three are true in a shipped build, so removing any one of them fixes it. Verified with a 200,000-row synthetic:

| SQLite | self-referencing FK | `ANALYZE` run | delete 400 rows |
|---|---|---|---|
| 3.45.1 | yes | yes | **4.07 s** |
| 3.45.1 | yes | no | 0.02 s |
| 3.45.1 | no | yes | 0.01 s |
| 3.50.4 | yes | yes | 0.02 s |

**Dropping the statistic costs nothing, and buys back the index.** Nothing searches by `source_video_id`: `crud/label_tree.py` projects it inside a `count(DISTINCT …)`, and `joinedload(File.source_video)` joins by `files.id`. `EXPLAIN QUERY PLAN` gives both the same plan with the row and without it. A query that did search by it is helped rather than harmed: with the row present the planner answers `SCAN files`, without it `SEARCH files USING INDEX idx_files_source_video`.

**Why the version alone is not the fix.** The packaged build carries whatever SQLite its frozen Python was built with, `_sqlite3.cpython-311-darwin.so` from Python 3.11.9 is 3.45.1, and that differs per platform and per build. Bumping it is worth doing but it does nothing for anyone already installed, and it is not something a test can hold in place. Dropping the row is correct on every version.

**`PRAGMA optimize` puts the row back, so there is none.** `set_sqlite_pragma` used to run one at connect. It analyses only tables the connection has already queried and ran before that connection's first statement, so it did nothing at all on 3.45 and rewrote this row on 3.50 and later, undoing the deletion on the very next connection. Measured on a 1 GB database: after startup the row was already back, because the first request opened a new connection. That was harmless in practice, since the versions that act on it are the versions without the planner bug, but it made the fix depend on a coincidence rather than on the code, and a future bundle could land on the wrong side of it. It is gone. Do not add one back, anywhere.

**`idx_detections_track` has the same shape.** `track_id` is NULL on every box that is not from a video, so its row reads `"<n> <n>"` as well. Every verify looks its boxes up with `id IN (...) OR track_id IN (...)`, so that a verdict reaches every box of a track, and 3.45 answered that with `SCAN detections` while the row was present: 2.2 s per statement on a 2.5M-box project, two statements per verify. Without the row it is `MULTI-INDEX OR`, two seeks. Found on 2026-11-22.

`test_a_fresh_connection_does_not_put_the_statistic_back` is the guard, and it builds its own engine on purpose: the pooled engine the other tests share never re-fires the `connect` event, so it cannot see this.

`tests/db/test_query_statistics.py` holds this. It asserts the row is absent and the others are present, plus a grep guard that fails when a new `ANALYZE` appears in `app/` outside the helper. It deliberately does **not** assert the query plan: the development and CI SQLite is 3.53, which uses the index either way, so a plan assertion would be green while the shipped app was broken.

## Database backups

The DB at `~/AddaxAI/addaxai.db` holds irreversible work (human verifications). It is the only piece of user state that cannot be rebuilt by re-running analysis, so it gets a backup story. Backups live under `~/AddaxAI/backups/` and use SQLite's online backup API (`sqlite3.Connection.backup`) so they are WAL-safe and produce a single consolidated `.db` file with no `-wal` / `-shm` siblings.

Four kinds of snapshot:

| Kind | When | Filename pattern | Retention |
|---|---|---|---|
| Daily rolling | App startup, in the background, throttled to one per UTC date | `addaxai-<utc-iso>.db` | Keep 5 newest |
| Pre-upgrade | Startup, only when alembic detects a pending upgrade | `addaxai-pre-upgrade-<rev>-<utc-iso>.db` | Keep 5 newest, one per revision |
| Pre-restore | Right before a restore swaps a backup in | `addaxai-pre-restore-<utc-iso>.db` | Keep 5 newest |
| Manual | User clicks "Back up database", or the app is about to wipe the DB | `addaxai-manual-<utc-iso>[-<note>].db` | Never auto-pruned |
| Manual to chosen folder | User clicks "Back up database" → "Save to chosen folder…" | `addaxai-manual-<utc-iso>[-<note>].db` in user-picked dir | Untouched by the app |

**The optional note lives in the filename.** The backup dialog offers a short note ("before the big run"), slugged to lowercase `[a-z0-9-]` and capped at 40 chars by `_slugify_note` in `backup.py`; the restore picker parses it back out of `_MANUAL_RE` and shows it on the card. No sidecar files and no registry, so the note travels with the file and there is no state to fall out of sync. Consequence: app versions from before the note feature do not match the noted filename and will not list such a backup in their restore picker (it stays restorable via "Restore from a file"). The frontend input mirrors the slug rule (`normalizeNote` in `BackupNowDialog.tsx`) so the field shows exactly what the filename gets.

**The daily snapshot runs in the background, and a snapshot is never half there.** It used to run before `/health` answered, 7 s on a 4.6 GB database at the first launch of every day. Now it is a startup background task: the online backup API copies while the app reads and writes. Because the user can quit in the middle of it, `snapshot_db` writes every snapshot under its final name plus `.partial` and renames it when the copy is complete. A leftover `.partial` is deleted at the next startup, before anything is served, so it never removes a copy that is still being written. The cost, accepted: on a hard disk the copy competes with image reading for a minute or more, and the WAL cannot be checkpointed while it runs.

**One pre-upgrade snapshot per revision.** A second copy of the same unmigrated DB is worth nothing and costs a full DB copy, so `pre_upgrade_backup` returns `None` when it already has one for that revision. Without that, repeated launches at the same revision push the real pre-upgrade snapshot out of the ring buffer with identical duplicates, which is exactly the snapshot that matters on the day a migration eats data. Two real ways that happens: a `uvicorn --reload` storm in dev (one observed run left 805 MB of five identical copies), and a user clicking Retry on the startup error page.

**Deleting the DB takes a manual snapshot first.** The `.wipe-db-on-next-launch` marker used to be reachable only by typing `RESET` in the Settings dialog. The startup error page can now write it behind a native confirm, which is a lighter gate on an irreversible action, so the lifespan snapshots the DB before it unlinks it. Manual snapshots are never auto-pruned and show up in the restore picker, so the wipe stays undoable.

**Restore flow.** The frontend posts `/api/backup/restore` with a source path. The backend validates it and writes `~/AddaxAI/.restore-on-next-launch` containing the absolute path. The renderer then asks Electron to quit; the next launch's lifespan calls `consume_restore_marker(settings)` before `init_db()`, which force-snapshots the current live DB to the ring buffer first, then swaps the source file in. The marker is consumed unconditionally even on failure, so a corrupt request can't loop the user through restore-fail-restore-fail forever; the live DB is left untouched on validation failure. The Electron startup error page writes the same marker directly, since a refused DB means the API never comes up.

**Validation is `PRAGMA integrity_check` plus an `alembic_version` row.** The version row is not pedantry: a DB without one predates 2026-05-08 and `init_db` refuses it, so accepting it here would restore a file that fails on the very next launch, with nothing telling the user that the file they picked was the problem.

**Key files:**

| File | Purpose |
|---|---|
| `backend/app/db/backup.py` | Snapshot / validate / ring-buffer logic, restore-marker helpers |
| `backend/app/api/routers/backup.py` | `/api/backup/{dir,list,snapshot,restore}` endpoints |
| `backend/app/main.py` lifespan | Consumes the restore marker, takes the pre-upgrade snapshot before `init_db()`, starts the daily one in the background |
| `backend/app/core/startup_error.py` | Writes the refusal the Electron error page reads |
| `frontend/src/components/diagnostics/BackupNowDialog.tsx` | Manual backup UI (ring buffer or chosen folder) |
| `frontend/src/components/diagnostics/RestoreBackupDialog.tsx` | Restore UI with type-`RESTORE`-to-confirm gate |
| `frontend/src/components/layout/AppHamburger.tsx` | Back up / Restore / Open backups folder menu items |
| `electron/src/main.ts` (`db:restore`, `db:reset`) | The same two actions when the backend will not start |

Pre-init backups in lifespan are best-effort. If `~/AddaxAI/` is read-only or the disk is full, the failed snapshot is logged at error level and startup continues, so the user can at least open the app to see the diagnostic banner and react.

## Database connections

**One engine per process.** `get_engine()` builds the engine once and keeps it (`db/base.py`), so connections are pooled. It used to build one per call, which meant a new SQLite connection for every request: pragmas set again, the schema parsed again, an empty 64 MB page cache each time. The pool has no cap (`max_overflow=-1`): the default of 15 made the 16th concurrent session wait 30 s and then fail. When the configured database URL changes, which only the tests do, the engine is rebuilt.

**Statistics are per connection, so every `ANALYZE` replaces the pool.** SQLite reads `sqlite_stat1` once per connection and never again. Measured on 3.45.1: a pooled connection keeps planning with the statistics it started with, and the connection that ran the `ANALYZE` keeps the deleted `idx_files_source_video` row in memory (see "Never run a bare `ANALYZE`"), so a project delete on it would be the full-scan cascade again. `refresh_query_statistics` therefore disposes the engine: idle connections close at once, busy ones when their session ends. The dev SQLite plans the same either way, so `tests/db/test_engine.py` pins the mechanism, not a plan.

**A progress write never uses the worker session.** The database load and postprocessing of an analysis run in a thread with their own session, and they hold SQLite's one write lock until they commit: 8 minutes for a 191k-image deployment. The job row's percent used to be written through the worker's session on the event loop during that time. It waited out the 30 s busy timeout (`BUSY_TIMEOUT_S` in `db/base.py`), froze the app for that long, failed, and left the worker session unusable, so the run failed at the finish (2026-11-22). `_write_job_percent` in `detection_worker.py` now writes it in a session of its own, in a thread, and a locked database costs one tick and a warning. The rule that follows: the worker session must not hold a flushed, uncommitted write while a progress callback is awaited, or that write waits on the worker's own lock. Pinned by `tests/db/test_job_progress.py`.

## Only the app may call the backend

The backend listens on 127.0.0.1, but the user's browser runs on that machine too, so any web page they have open can send it requests. CORS does not stop those, it only hides the answer. `LocalOnlyMiddleware` (`app/core/local_only.py`) refuses a request whose `Host`, or whose `Origin` if it has one, is not `localhost` or `127.0.0.1`. It covers every route and the WebSocket. Any port passes, because the dev server can be moved.

Two things follow. **A `GET` never changes the user's data** (refreshing a cache is fine): a browser sends no `Origin` with a simple `GET`, so the guard cannot tell who asked. And a test that builds its own `TestClient` passes `base_url="http://localhost"`, because the default host is `testserver`. Pinned by `tests/api/test_local_only.py`.

## Endpoints and the event loop

**An endpoint that touches the database is a plain `def`.** FastAPI runs a `def` endpoint in a worker thread and an `async def` endpoint on the event loop. A query in an `async def` endpoint stops every other request, `/health` included, until it returns. On the seeded 1M-photo database five dashboard cards finished in the same 0.1 s because they had all waited behind one `async` endpoint. There are no exceptions to this rule, because the two reasons to be async are gone:

- The project timezone works from a thread (see "Datetime conventions").
- `ws_manager.register_start` hops onto the loop by itself when called from a worker thread (`anyio.from_thread.run_sync`).

A streaming endpoint is a `def` too: it does its queries and returns a `StreamingResponse` over an async generator, which Starlette runs on the loop. The generator itself must not query (`stream_sort_async` and friends in `services/label_service.py` build their parameters before they return the stream). `tests/api/test_no_db_on_event_loop.py` fails when an `async def` route takes a session from `get_db`.

**A threshold change owns it too.** The recount runs inside the `PATCH`, in one transaction that holds the write lock, so Settings, "Refine results" and the folder-run layout show `ApplySettingsModal` until it is done. A new place that changes `counting_threshold` has to do the same, or every other save fails after 30 s.

**A job owns the app while it runs.** Jobs (analysis, reprocess, re-embed) are coroutines on that same loop, and they are the exception to the rule above. Each shows a progress window that cannot be closed, and the user is meant to wait: many run on a CPU laptop, where other work during inference is a bad idea. So a step inside a job may block the loop for a few seconds. Move one to a thread only when it blocks so long that the progress window looks dead, or longer than the two minutes after which Electron lets the laptop sleep (`KEEP_AWAKE_MAX_MISSES` in `electron/src/main.ts`). Those are the database load, postprocessing, sequence generation and the closing `ANALYZE`. The embedding save was looked at and left on the loop (30 s for 172,000 boxes): the window already shows "Finalizing..." with a spinner during it, so a thread would change nothing the user sees.

## The independent events cache

Statistics count independent events: sequences of one species at one camera, chained by the project's independence interval, each event counted by its highest sequence (`api/crud/independent_events.py`, where the rule is written out). Working that out takes a few window-function passes over every count row of a project. On a 900K-photo project that is 5 s in SQLite, where a plain sum takes 0.8 s, and a dashboard asks about six times. So the answer is kept in a table, and the database itself says when it is out of date.

**Two tables, both derived and safe to empty** (`models/independent_event_cache.py`):

- `independent_event_cache`: one row per `sequence_observations` row that speaks for an event, with the event's id and start.
- `independent_event_stale`: the cameras (deployment plus `Sequence.camera_key`) whose rows are out of date.

**Six triggers mark what changed** (`db/triggers.py`). They fire on writes to count rows, to sequences and to `projects.independence_interval`, and add the camera to the stale table. Writes come from a dozen places, some of them raw SQL (package import, taxa list relink, foreign key cascades and `SET NULL`), so a call to "mark stale" in Python would be forgotten somewhere. These are the only triggers in the database:

- They are not in a migration. A migration that rebuilds a table drops its triggers without a word, and a shipped migration cannot be corrected later.
- `init_db` creates them at every start, and drops them before a pending upgrade so a migration never trips over them.
- The test suite creates them too (`tests/conftest.py`), so every test writes through them as the app does.

**A refresh recalculates only stale cameras.** `independent_events(db, project_id)` calls `refresh` first:

- If the project has a stale camera, `refresh` deletes those cameras' cache rows and inserts them again with the same query that runs live, in one transaction.
- Then the statistic reads the cache. Because the camera is the unit, one verify in a 900K-photo deployment of 100 camera folders recalculates one folder (under 0.5 s).
- Jobs that regroup a whole project (reprocess, the end of an analysis, a package import) call `refresh` themselves, so the next page visit does not pay for it.
- The first statistics request of each project after the update fills its cache: 0.3 s for an ordinary project, about 20 s for Simon's 900K-photo one.

**A statistics request may write, but never someone else's work.** `refresh` commits on the caller's session, so it only runs when that session has nothing pending and no transaction open. An export or import that reads statistics inside its own long transaction therefore gets the live answer, and its work is never committed or rolled back halfway. When another connection holds SQLite's write lock (a job saving results can hold it for minutes), `refresh` waits 250 ms, gives up, and the statistic is calculated live. A number never depends on the cache, only its speed does.

**The cache is keyed on the count row's SQLite rowid, not its text id.** A join on the integer costs about what a plain sum does; a join on the text id made statistics 3.5 times slower. Rowids are stable except through a table rebuild or a `VACUUM`, so:

- `init_db` empties the cache before a pending migration, in the transaction that drops the triggers (`empty_event_cache`), and at every start marks every camera stale when the cache is empty (`mark_stale_if_cache_empty`). So an empty cache is never read as a fresh one, also when the start that migrated died halfway.
- Nothing vacuums the main database. `tests/db/test_independent_events_cache.py` fails when code does; vacuuming it would need those two steps first. The project package file is a separate database and is vacuumed as before.

Tests: `tests/api/test_independent_events.py` checks every case of the rule against the cache and the live query at once, and `tests/api/test_independent_events_cache.py` checks the cache equals the live answer after every kind of write. Removing any one trigger fails at least one of them.

## Removing the legacy AddaxAI install

AddaxAI 7 installs to different locations than AddaxAI 6, so upgrading leaves two full apps on the machine, the old one holding 10 to 30 GB of conda envs and model weights. The app finds the old install and offers to delete it.

**Where legacy lives** (verified against the legacy repo's own install scripts):

| OS | Install root | Also |
|---|---|---|
| Windows | `%USERPROFILE%\AddaxAI_files\` | junction `%USERPROFILE%\EcoAssist_files` pointing at the root, plus a manual-install variant at `%ProgramFiles%\AddaxAI_files` |
| macOS | `/Applications/AddaxAI_files/` | desktop symlink `~/Desktop/AddaxAI.app` |
| Linux | `~/.AddaxAI_files/` | `~/Desktop/Linux_open_AddaxAI_shortcut.desktop`, `~/.icons/logo_small_bg.png` |

Legacy writes nothing outside that tree. Its analysis outputs land in the user's own image folders and a destination folder they picked, so no user data is at risk.

**Why this is not in the installers.** macOS ships a dmg and drag-to-Applications runs no code. The Linux deb `postinst` runs as root, so `$HOME` is root's home and `$SUDO_USER` is unset under App Center / PackageKit. Only Windows NSIS could do it, which would mean one platform covered and three implementations. One Python implementation running as the logged-in user covers all three, with the right permissions on each.

**Detection is one rule on every platform:** `<root>/AddaxAI/AddaxAI_GUI.py` exists. Folder name alone would be wrong on Windows, where our own installer creates `AddaxAI_files` just to hold the Timelapse shim.

**The Windows shim exception.** `electron/build/installer.nsh` writes a Timelapse launcher to `%USERPROFILE%\AddaxAI_files\AddaxAI\open.bat`, inside the legacy install root. Timelapse still looks for that path, so the purge deletes everything under `AddaxAI_files` **except** that one file. Do not "simplify" this into deleting the whole root.

**Junctions.** NSIS `RMDir /r` follows a junction and deletes through it. Python's `shutil.rmtree` has not followed junctions since 3.8 but raises on a top-level one, so `legacy_install._remove` detects a junction and calls `os.rmdir()`, which drops the reparse point and leaves its target alone. `os.path.isjunction()` is not usable: the frozen build runs Python 3.11 and that helper landed in 3.12.

**Desktop entries are only touched during removal, never during the scan.** On macOS, reading `~/Desktop` triggers a permission prompt for a non-sandboxed app. The scan runs on every launch, so scanning the Desktop would prompt every user including those who never had legacy installed.

**Failure handling.** There is no pre-flight "is legacy running" check. The purge runs, then `remove()` re-checks the marker and returns any surviving paths, and the UI says to close the old app and retry. One rule that covers a running legacy app, antivirus locks and open file managers, on every platform, with no extra dependency.

**The disk-space dead end.** Setup refuses with a 507 below 7 GB free, and the removal prompt only appears once setup has finished. A user with a 15 GB legacy install and a nearly-full disk could therefore never reach the thing that would free the space. `_legacy_disk_hint()` in `routers/setup.py` appends the legacy path to that error so they can delete it by hand. Keep the hint best-effort: it must never turn a clear 507 into a 500.

**Not covered:** installs moved by hand to a custom path (legacy's docs sanction moving to Program Files; EcoAssist 4.x let users type any path). The Program Files copy is reported so the user can delete it, everything else is out of scope. No disk scan.

| File | Purpose |
|---|---|
| `backend/app/services/legacy_install.py` | Path table, detection, purge |
| `backend/app/utils/fs_remove.py` | `safe_rmtree`, shared with the reset flow |
| `backend/app/api/routers/setup.py` | `/api/setup/legacy-install` and `.../remove` |
| `frontend/src/components/diagnostics/RemoveLegacyDialog.tsx` | The dialog |
| `frontend/src/components/layout/MenuCommands.tsx` | Auto-prompt, menu command, dismissal flag |

The junction branch cannot be tested on the Linux and macOS CI runners, so it is verified by hand on Windows.

## The Windows installer never touches the data folder

electron-builder's uninstaller ends with `RMDir /r $INSTDIR`, and an update runs the *old* version's uninstaller before installing. The installer lets the user pick any folder, so an app installed in `%USERPROFILE%\AddaxAI` deleted the whole data folder on its next update, database and backups included. That happened to a user on 2026-10-13 (7.8 to 7.14), and nothing could be recovered.

**The rule:** the install folder and the data folder are never the same and neither lies inside the other. `AddaxAIDataDir` in `electron/build/installer.nsh` is the one answer to where the data folder is: `ADDAXAI_USER_DATA_DIR`, else `%USERPROFILE%\AddaxAI`, else `<SystemDrive>\AddaxAI-data` when the user folder has a character outside ASCII and no environment was ever built in it, because micromamba cannot open its spec file on such a path; a per-user install then sets the variable for the user. `AddaxAIOverlapsDataDir` checks that answer against the install folder, and the comment blocks above both say where it is checked and why. In short: an existing install in the data folder has its uninstall entry and `Uninstall AddaxAI.exe` removed before the old uninstaller can run, an interactive install is sent back to the folder page, and a silent one exits with code 3 and writes `%TEMP%\AddaxAI-Setup-error.txt`. A silent install is never redirected to another folder.

**Why no `customRemoveFiles`.** It would make our own uninstaller delete only what it installed, but it cannot help the users who need it: on an update the uninstaller that runs is the one already on their disk. With the checks above, `RMDir /r` only ever runs on a folder without data.

**Testing.** There is no test harness for NSIS. `electron-builder --win nsis` compiles the script with `-WX` (it also runs on macOS and fetches its own tools for an unsigned build), which catches syntax and reference errors. Behaviour is checked by hand on Windows: a fresh install into the data folder, an update of a 7.15.0 install that sits in it (interactive and `/S`), a normal update, an uninstall, and a fresh install on an account whose name has an accent, which must land in `C:\AddaxAI-data`.

## Linux runs under Xwayland

The menu entry starts the app with `--ozone-platform=x11` (`executableArgs` under `build.linux` in `electron/package.json`, written into the Exec line of the `.desktop` file). Since Electron 38 the app would otherwise run as a native Wayland client on a Wayland desktop. There the window sizes itself from `screen.getPrimaryDisplay().workAreaSize`, and a Wayland client is not told where the panels and dock are, so on a screen narrower than about 1100 px the window did not fit beside the dock: the File menu and the close button were out of reach and Maximise made it wider (found 2026-12-21 on Ubuntu 26.04). Under Xwayland the work area is known and the window fits, as it did on Electron 34.

The flag is in the launcher because that is where it was tested. Setting it in code with `app.commandLine.appendSwitch` was not tried: it only works if Electron reads it after the main script has run. A start from a terminal without the flag still runs on native Wayland. Drop the flag only together with a window size that does not depend on the work area.

## Background photos

Two screens sit on a full-bleed photo, the home screen and the setup screen, and both take it from `PhotoBackdrop` (`components/layout/`): one photo per data type, not per screen. `home-background.webp` for camera trap, `underwater-background.webp`, a BRUV frame, for underwater, both in `frontend/public/`. The two screens used to have a photo each and they were the same picture twice, so the second one went; if they ever need to feel different, the scrim is the cheap lever. Both are heavily blurred, which is what keeps them cheap: there is no fine detail left for the encoder to spend bits on, and because the result is soft, the browser stretching the image across a much wider window is invisible. That is why these land in the tens of KB while the phone photos they came from are several hundred.

Recipe, from a source photo that never enters the repo:

```python
im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")   # phone photos carry rotation
im = crop_to_3_2(im)
im = im.resize((1024, 683), Image.LANCZOS)
im = im.filter(ImageFilter.GaussianBlur(1.92))                 # 3.0 at 1600px wide, scaled
im.save(out, "WEBP", quality=55, method=6)
```

Blur first, then encode; the order is the whole trick. Resolution is the cheapest knob: measured against a 1600px reference, dropping to 1024px costs almost nothing once the image is blurred, and halves the file. Do not skip `exif_transpose`, or a portrait photo silently ships on its side.

The scrim over the photo is a CSS gradient, not baked into the image, so darkening or lightening it later costs no re-encode. Keep it that way.

Both screens put the teal wordmark on a frosted plate (`components/layout/LogoPlate.tsx`), because the wordmark is teal on transparent and disappears straight into a forest without one.

### The macOS installer window

The drag-to-Applications window is `electron/build/background.png` plus `background@2x.png`. No configuration points at them: `dmg-builder` looks in the build resources folder for `background.tiff`, then `background.png`, and only falls back to its own grey template if neither is there. Drop the files in and they are used.

**The size sets the window.** With no `dmg.window` in `package.json`, electron-builder takes `windowWidth` / `windowHeight` straight off the background image, and the icon coordinates already in `dmg.contents` (`130,220` and `410,220`, which are icon *centres*) are placed for the 540x380 default. So the image is exactly 540x380 and the retina copy exactly 1080x760. Change the size and the icons land wrong. `tiffutil` merges the pair at build time; it lives in `/usr/bin` on stock macOS, so the runner has it.

**It is flat white, and that is the point.** It used to be a blurred photo of an African landscape. With a background *picture* Finder stops adapting the filename colour to dark mode and draws `AddaxAI` and `Applications` in black in both modes, so the photo had to be blended 55% into white to get those labels from 3:1 to 7.7:1. A picture you have to half-erase to make the window usable is not earning its place, and it read as a faded stock photo. White takes the labels to 21:1 in both modes and makes the contrast question disappear. The labels sit in the bands `x 75..185` and `x 355..465`, `y 258..280`, if anything ever goes back on top of them.

The wordmark is the text only, set on one line: `AddaxAI` is one word, and the addax mark is already in that window, 60 px below, as the thing you drag. The logo files have it on two lines, so the recipe takes the two lines apart and rejoins them on a shared baseline. It measures the logo rather than carrying pixel coordinates from one export of it, and asserts what it found, because a re-exported wordmark with different padding would otherwise crop silently wrong. The join is 8 px: the gaps between the letters of `Addax` are 24 to 30 px, and using those reads as two words.

```python
alpha = np.array(Image.open(wordmark).convert("RGBA"))[:, :, 3]
cols = alpha.max(axis=0) > 0
text_x = next(x for x in range(1, len(cols))                      # past the mark
              if not cols[x] and cols[x - 1] and x > src.width * 0.3)
bands = blank_row_split(alpha[:, text_x:])                        # the two lines
assert len(bands) == 2
addax, ai = [tight_crop(src.crop((text_x, y0, src.width, y1))) for y0, y1 in bands]
word = paste_on_shared_baseline(addax, ai, gap=8)

im = Image.new("RGB", (540 * s, 380 * s), "white")                # s = 1, then 2
im.paste(resize(word, width=240 * s), (centred, 68 * s))
#   line (215,220)->(320,220) width 5, head (340,220),(318,208),(318,232), fill #0f6064
im.save(out, "PNG", optimize=True)                                # PNG or TIFF only
```

The arrow is drawn in because the default template had one and it is the only thing telling a first-time user what to do.

## Linting (CI enforcement)

The frontend is linted with **eslint** on every push and PR, next to the typecheck and the unit tests. Warnings fail the build too, so a rule is either on or off:

```bash
cd frontend
npm run lint                  # eslint . --max-warnings 0
npm run typecheck             # tsc -b
npm test                      # vitest
```

`frontend/eslint.config.js` switches off the React Compiler rules that `eslint-plugin-react-hooks` 7 ships, because the app does not use the compiler. Turn them on together with it. An `eslint-disable` comment needs a reason next to it, and one that no longer silences anything is an error.

For the backend, GitHub Actions runs **ruff** on every push and PR (`ruff check app tests`). The build fails if there are any errors, so check locally before pushing:

```bash
cd backend
ruff check app tests          # check only
ruff check app tests --fix    # auto-fix import sorting (I001) and unused imports (F401)
```

**Common pitfalls that CI catches:**

| Rule | What it means | How to fix |
|------|---------------|------------|
| **E501** | Line exceeds 100 characters | Break the line: wrap args, use intermediate variables, etc. |
| **I001** | Imports not sorted | Run `ruff check --fix` (auto-fixable) |
| **F401** | Unused import | Remove it, or run `ruff check --fix` |
| **F841** | Variable assigned but never used | Remove the assignment |
| **B904** | `raise` inside `except` without `from` | Use `raise ... from err` or `raise ... from None` |

The max line length is **100 characters** (configured in `pyproject.toml`). This is the #1 source of CI failures, so keep lines short.

## Testing

Backend tests use **pytest** with an in-memory SQLite database. Each test gets a fresh DB session that rolls back after the test, so tests are fully isolated.

```bash
cd backend
pytest                        # run all tests
pytest tests/api/             # run only API tests
pytest tests/ml/              # run only ML/taxonomy tests
pytest tests/integration/     # run integration tests
pytest -x                     # stop on first failure
pytest -k "test_label_tree"   # run tests matching a name pattern
```

Coverage is collected automatically (`--cov=app` in `pyproject.toml`).

Tests that need **exiftool** are skipped when it is not on the PATH, and the end of the run says how many (`_skip_without_exiftool` in `tests/conftest.py`). An installed AddaxAI does not count, because the tests use their own empty data folder. In CI nothing is skipped for this: a missing exiftool fails there. To run everything, install it:

- Windows: `winget install OliverBetz.ExifTool`
- macOS: `brew install exiftool`
- Linux: `sudo apt install libimage-exiftool-perl`

`requirements.txt` also installs `scipy` and `lap`, which the bundled backend never imports: the vendored tracker (`ml/inference/botsort.py`) runs inside the model envs, and its tests need them on the dev interpreter. `backend.spec` excludes both.

**Test structure:**

| Directory | What it tests |
|-----------|---------------|
| `tests/api/` | API endpoints via FastAPI `TestClient` |
| `tests/ml/` | ML utilities (taxonomy parsing, rollup, postprocessing) |
| `tests/integration/` | Multi-step pipelines (sequence generation, detection pipeline) |
| `tests/models/` | SQLAlchemy model constraints and relationships |
| `tests/` (root) | Standalone unit tests (scoring, websocket, etc.) |

**Writing tests:** Use the factory helpers in `tests/conftest.py` (`make_project`, `make_site`, `make_deployment`, `make_file`, `make_detection`, `make_sequence_with_files`) to build test data. Use the `client` fixture for API tests and the `db` fixture for direct DB tests.

### The test session reads the way the app reads

`tests/conftest.py` builds its session with `autoflush=False`, matching `get_session_factory()` in `db/base.py`. That is not a style choice: it is the one setting that decides whether the suite can see a whole class of bug.

SQLAlchemy's default is `autoflush=True`, where every query writes the session's pending changes before running. Code that sets an attribute and then asks the database about it therefore reads the new value in a test and the old row in the app. Anything shaped "set it, then query it" is correct in the suite and stale in production, and nothing points at the difference.

That is how the `File.verified` rollup shipped broken. `recompute_file_verified` counts a file's unverified detections in SQL, and its callers set `det.verified = True` in Python first. Relabelling a detection left the file unverified, so `addaxai-files.csv` exported `is_verified = FALSE` for files the user had judged; relabelling the same detection a second time corrected it, because by then the first write had landed. The fix is one `db.flush()` at the top of `recompute_file_verified`, put there rather than at each call site so no caller can forget.

Aligning conftest surfaced three further failures of the same family (`test_sequences.py`, `test_export.py`). All three were test setup rather than app code, and all three are fixed by flushing at the point the test stops being able to lean on autoflush. Resist the other repair: adding a defensive flush inside the production function makes the tests pass and hides that they were building state the app never builds.

`test_the_test_session_keeps_the_apps_flush_semantics` asserts both halves, so the app turning autoflush on and the test session drifting back to the default each go red. A suite that reads differently from the app is not testing the app.

**The matching rule on the write side: `get_db` never commits.** It yields a session and closes it, so whatever a route leaves pending when it returns is discarded, silently. A helper that deliberately does not commit needs a caller that does, and that commit must not be conditional. `_recalculate_max_n` in `routers/detections.py` returned early when the detection's file belonged to no sequence, which threw away the `recompute_file_verified` write sitting behind it: drawing a box saved the box and lost the rollup. A file has no sequence only where sequence generation never reached it, e.g. an analysis run that failed part way, which is why it went unnoticed.

`test_drawing_a_box_marks_the_file_verified_past_the_request` pins it, and the shape of that test is the point: it calls `db.rollback()` after the request, which discards exactly what `close()` discards and keeps everything already committed. Without that line the assertion reads the still-open transaction and passes whether or not the commit happened. A test that asserts a write survived has to cross the request boundary somehow, or it is asserting nothing.

### Electron end-to-end tests

`electron/tests/` holds Playwright tests that launch the real app, which spawns the real backend against a real database.

```bash
cd electron
nvm use 22
npm run test:e2e
```

They exist for the startup error page, which has no unit-testable seam: the backend refuses a database and exits *before* the API or the frontend exist, so the whole recovery path lives in the main process (a file the backend writes, a page rendered from it, two IPC handlers writing marker files the backend consumes next launch). Only running the app proves those line up.

Two settings exist so they can run in isolation, and both are worth knowing about outside tests too:

- `ADDAXAI_USER_DATA_DIR` is honoured by the Electron side as well as the backend, so the whole app can point at a throwaway directory. Every path in `main.ts` derives from it. It has to: the two processes talk to each other through files in there, so a value they disagree on means markers land where nothing reads them. On the backend, `database_url` and `models_dir` derive from it too (a `model_validator` in `config.py`); explicit `ADDAXAI_DATABASE_URL` / `ADDAXAI_MODELS_DIR` still win, and `tests/test_config.py` pins the derivation plus a guard that bans `Path.home()` outside `config.py` and `legacy_install.py`. This is also the supported way to run on machines where group policy blocks executables in user profiles: install the app to an allowed folder and set `ADDAXAI_USER_DATA_DIR` machine-wide (user docs: `docs/docs/help/locked-down-computers.mdx`). Every backend env var carries the `ADDAXAI_` prefix (`env_prefix` in `config.py`), because generic names like `DATABASE_URL` collide with other tooling; the one deliberate exception is that the HuggingFace mirror settings also honour the ecosystem names `HF_ENDPOINT` / `HF_HUB_DISABLE_XET` as fallbacks (`app/__init__.py` propagates the prefixed names to them for huggingface_hub itself).
- `ADDAXAI_BACKEND_PORT` moves the backend off 8000. The app kills any AddaxAI backend already holding its port, so without this a test run would kill your dev server.

Native dialogs cannot be driven from Playwright, so `dialog.showOpenDialog` / `showMessageBox` are stubbed via `electronApp.evaluate()`, along with `app.relaunch` (which would otherwise leave a second app running). What is under test is the wiring from button to marker file, not Electron's own APIs.

Note that `npm run build` only typechecks `src/`; Playwright transpiles the specs without typechecking them.

## Quitting while the backend works

Quitting stops the backend and whatever it is doing, so `before-quit` in `electron/src/main.ts` asks first when `backendIsWorking()` says yes: "Keep running" or "Quit". That function is the one definition of working (running jobs, the setup install, model downloads) and the keep-awake poll uses it too. The quit asks it fresh, because the poll's answer is up to 30 seconds old and a run closed right after its start is the case to catch. A backend that does not answer has no work to lose, so the quit goes ahead.

Outside macOS the window's `close` is sent through `app.quit()`, so the window still exists when the answer is "Keep running". Restore and relaunch use `app.exit()` and are never asked.

The question, the answer and every quit leave a line in `backend.log` through `logToBackend`, marked `[Electron]`. The main process has no log of its own in a diagnostics bundle, and without these lines a run the user stopped and a run the machine stopped look the same: the log just ends. A log that ends without `Quitting: stopping the backend` was not a normal quit. Why: a user's overnight runs died five times with nothing in the report to say how (2026-11-23).

The log ending without a quit line still leaves two cases: Windows ended the session (shutdown, restart, sign-out), or the app died hard (crash, kill, power loss). Windows gives no `before-quit`, only `session-end` on the window, so that handler writes the shutdown sentinel `.last-shutdown-clean` itself, with `session-end` as its content where a quit writes `quit`. The next launch reads it in `snapshotPreviousShutdown`, puts `previous_shutdown` (`quit`, `session-end` or `unclean`) into `.last-launch-status.json`, and logs one line once the backend is up: `Previous session ended by a quit`, `... was ended by Windows ...` or `... without a clean shutdown ...`. The line is the record, because the JSON only ever describes the latest launch. A session ended by Windows therefore counts as a clean shutdown: the app did not crash. The handler does not read the `reasons` Electron passes with `session-end`, so shutdown and sign-out read the same.

Pinned by `electron/tests/quit-confirm.spec.ts`.

## Detection threshold and verified override

Three confidence values exist and must not be confused:

1. **MD output**: MegaDetector always runs at `MD_OUTPUT_CONFIDENCE_THRESHOLD = 0.01`, passed as `--threshold` (images) and as the tracker's low threshold `--track_low_thresh` (videos, see "Every video is tracked": a box that low is stored only when it extends a track that started at the default counting threshold). Everything at or above it is stored: raw results.json, the database, and `addaxai-recognitions.json`, which is the one export that still carries every stored box on every frame.

   **That 0.01 is our cap, not MegaDetector's.** MD's own floor is 0.005 and its docs advise never going below that. We cap higher because 0.005 stored a tail nothing in the app could address: every confidence slider bottoms out at 0.01 (`CONFIDENCE_SCALE_MIN`), the classification gate at 0.1, counting at 0.2, best-frame scoring at 0.3. Measured on a real 24,337-detection database before the change, **19% of all detection rows sat between 0.005 and 0.01**, none ever verified, classified, counted or visible. They cost disk, delete time and query time and bought nothing. Raising it changes no behaviour, because every consumer already sits far above 0.01.

   It applies to new analyses only. Rows already stored below 0.01 stay put, harmless and unreachable, until a re-analysis replaces them; there is deliberately no migration deleting them (a data migration touching rows needs its own test, and a re-analysis clears them for free). Consequence to know: `addaxai-recognitions.json` from a new run carries fewer near-noise boxes than one from an old run of the same folder, which is what Timelapse reads.

All confidence defaults live in `backend/app/core/confidence.py`, mirrored by `frontend/src/lib/confidence.ts`. Change them there, never as literals at call sites.
2. **`Project.classification_gate`** (default 0.1): detection confidence above which animal crops are classified and embedded. Inference-time; changing it applies to new analyses. Gating both per-crop model passes is what keeps the untresholded MD output from multiplying compute. The value a run used is recorded on its deployment (`classification_gate_used`) as an audit field; nothing user-facing reads it.
3. **`Project.counting_threshold`** (default 0.5): the counting/visualization filter described below. A folder run gets the same default and the same meaning; it is not pinned to the classification gate (that pinning was removed, see the comment in `routers/folder_runs.py`). The default was 0.2 until 2026-09-14, MegaDetector's own *display* default for v5 inherited as the counting floor; the tracking benchmark (`TRACKING_BENCHMARK_RESULTS.md`) measured MaxN against human counts on three datasets and found 0.2 overcounting everywhere, with the exact-count peak flat between 0.4 and 0.6 for MD5A (PanAf500 video 57% to 69%, SA-FARI video 66% to 72%, iWildCam photo sequences 64% to 71%). It is one number for every detector by decision; the underwater detectors were not measured, and a sweep on labelled BRUV clips is the open follow-up. Projects keep the value they were created with.

**One scope for every table, in both modes.** `iter_scoped_files` (`crud/export.py`) always applies the threshold plus the verified override, the species exclusion, and the visible-frame rule, all in the Detection join's condition so a file whose boxes all fail still gets its row. Camtrap DP reads the same scope: one observation per photo box and one per video track. So `addaxai-detections.csv`, the XLSX detections sheet, `addaxai-files.csv`, `addaxai-summary.csv` and `counts.csv` all describe the same population, and that population is what the Labels grid shows. The summary is built from the same scoped rows as the detections table, so its `n_detections` is that table's row count per species by construction. There used to be an `apply_threshold=False` escape hatch that the two folder-run table writers passed; it produced a workbook whose own sheets disagreed, and users read the surplus rows as species the app was hiding from them. Deleted. The complete record is `addaxai-recognitions.json`.

Detections below `counting_threshold` are hidden from the UI. However, verified detections always pass, regardless of confidence. A human verification is a stronger signal than a model score.

**The rule:** anywhere you query detections and the result is user-facing, apply:

```python
threshold_or_verified(threshold)  # ml/label_exclusion.py
```

It expands to "confidence at or above the threshold, OR verified as
something real": the verified override, minus rejected boxes that never
passed the threshold on their own. That refinement is what keeps the
weak boxes a file sign-off rejects (see "Verifying a file rejects its
invisible detections") buried, so do not inline the plain
`or_(confidence >= threshold, verified)` — every backend module that
counts, lists, filters, displays or exports detections calls the helper
(`statistics`, `label_tree`, `sequence`, `sequence_observation`, `export`,
`performance`, `file`, the routers, the media output writers,
`embedding_utils`). The similarity sort worker keeps a hand-written SQL
copy (no `app.*` on its path); it is marked at both ends.

**When adding a new query that touches detections**, check whether the result is user-facing. If yes, call the helper. If you skip this, detection counts and filter options will be inconsistent with what the user sees in the verification grid.

**Three exceptions where the helper does not apply:**
1. **User-driven confidence range filters** (e.g. a max_confidence ceiling). When a user explicitly sets a confidence range, respect it literally. The override only applies to the project's threshold floor, not to user-specified ceilings. The classification confidence range is different again: it is a filter on the classifier's score, so it applies to classified boxes only and an unclassified box passes it at both ends (`classification_score_in_range` in `ml/label_exclusion.py`, with the sort worker's SQL copy). A bare `label_confidence >= min` hid every unclassified box the moment the slider left its floor, and those are exactly the boxes a person needs to find to label by hand.
2. **Per-file detection lists** (`crud/detection.py`). These serve the file detail view where the caller controls what to show. Not tied to the project threshold.
3. **The anonymise blur** (`annotated_copies.py`) keeps the plain threshold-or-verified clause on purpose: privacy costs are asymmetric, so a person box a reviewer waved off is still blurred.

**Common mistake:** writing `Detection.confidence >= threshold` without the override. This silently drops verified low-confidence detections from counts, filters, and charts. The result is that users see different numbers on different pages.

**The same rule applies to what is drawn, not only to what is counted.** `frameBoxes` in `frontend/src/lib/track-utils.ts` is the one place a bounding box is admitted to a rendered still, and the player's `buildOverlayIndex` shares its per-box rule (`drawsInClip`); both carry the override too. Relabelling never rewrites `Detection.confidence` (`bulk_relabel` and `update_detection` both leave it alone), so a box a human confirmed at 3% keeps that 3% forever. Without the override such a box earns a card, a count and a MaxN, and then paints no rectangle on the photo those numbers describe.

It also refuses a box a person **rejected**, mirroring `is_a_real_detection()`. A falsed box is already out of every count, so outlining it argues with the number printed beside it. The row itself is kept (see "Non-label classifications are kept as rejected rows"), it is just not drawn on any counting surface.

**Holding I shows the rest, and only while held.** The Files viewer and the Counts modal have a rail button and the `I` key that draw `hiddenFrameBoxes` (`track-utils.ts`): every stored box of the frame on screen that `frameBoxes` leaves out, below the threshold, marked false or on a track not on show. It answers "did the AI miss this animal, or find it at 12%?" without moving the threshold. It is built on `frameBoxes`, so a box is never in both. The boxes are dashed, take no clicks and stay out of the annotated download. It is a hold, never a toggle (`useHoldToPeek` in `viewer-tools.ts`, which also lets go when the window loses focus), because a view of non-results that could be left on would have people verifying with it. Off while a clip plays: the boxes would flash past unreadable, and a paused still always sits on a sampled frame. With nothing extra stored, the picture says "No other boxes on this frame", since a hold that changes nothing looks broken. The Detections modal has no button: it judges one detection, and this question starts from a whole file.

**Both rules live in `passesDrawFilter`, and a clip's track rule in `drawsInClip`.** `VideoPlayer` draws every frame's boxes over the real video on purpose, so it cannot take the frame gate, and it used to carry its own inline `confidence < threshold` instead. Neither rule reached it, and the result was one sequence modal disagreeing with itself: in the Counts sequence view a box a human confirmed below the threshold drew in frame mode and vanished on play, while a box they rejected did the reverse. The stills then fell behind the same way on 2026-10-30, cutting per box at the threshold while the player drew every frame of a track on show. If a new surface needs the rules without the frame gate, call `drawsInClip` (clips) or `passesDrawFilter` (photos); do not inline the comparison again.

**No rule reads who drew a box.** A drawn box is created verified at confidence 1.0, so every rule above treats it like any confirmed box, and a drawn box the person later marked false disappears like any rejected box. If you ever do need provenance (exports, debugging), `job_id is None` is the only exact marker: `create_human_detection` is the sole writer that leaves it unset. Do not substitute `confidence == 1.0` (true today only by construction) or `classification_method == "human"` (set by *relabelling* a machine box as well).

**A frontend type is not evidence that a field is on the wire.** `schemas/file.py` has its own `DetectionResponse`, separate from the one in `schemas/detection.py`, and it carried neither `verified` nor `job_id` while `api/types.ts` declared both. Neither type checker can see that: TypeScript believes its own declaration and Python never reads it. Both fields are now required there rather than defaulted, so a missing one fails loudly instead of arriving as a plausible `undefined` that reads as "not verified" and "not human-drawn". `tests/api/test_file_detection_wire_fields.py` asserts the wire, which is the only place the two sides meet; a frontend unit test would build its fixture from the same lying type and pass.

## Verifying a file rejects its invisible detections

Signing a file off on the Files tab says "the boxes you can see are all
there is". `set_file_verified` (`crud/file.py`) makes that true: on the
file's visible frame, every box the person could not see (below
`counting_threshold` and not verified) is rejected the way the X key
rejects a box (`mark_detections_false` in `crud/detection.py`: label
"false detection", verified, `classification_method = "human"`, same
per-project taxonomy row), and every box they could see is verified. One
rule for empty and non-empty files alike, and for every box whoever drew
it: a drawn box is created verified at confidence 1.0, so it is always
visible and never hit. Unverifying a file clears `verified` on every box
of the file, drawn ones included; the next reprocess then overwrites the
unverified rejects with the machine's own call, so an untick genuinely
hands the file back to the AI. Both paths re-derive `observation_type`
and the sequence MaxN, as the detection endpoints do. Verify is idempotent,
so a second Enter picks up boxes added since.

**Why reject rather than leave the weak boxes.** Left alone they made
"verified" true only at the threshold it was checked at: drop the
confidence slider and the file came back carrying a 3% smudge while
still flagged verified. They used to be DELETED instead, which had two
costs the rejection does not: the reprocess matcher reported the deleted
boxes as errors on any signed-off-then-unticked file forever (measured:
13 phantom errors for one file), and nothing short of a full re-analysis
could bring them back.

**The scope rule is what makes rejection viable.**
`threshold_or_verified(threshold)` in `ml/label_exclusion.py` is the
user-facing scope predicate: a detection passes on its own confidence,
or because a human verified it *as something real*. A rejected box below
the threshold fails both halves, so it stays invisible at every
threshold, in every list, count, export, media output and performance
metric. Without that refinement the rejected rows are verified and the
plain threshold-or-verified rule surfaces all of them (a real project
measured 4,050 weak boxes against 7,526 passing ones). Every user-facing
query goes through the helper; the two hand copies (the similarity sort
worker's SQL and `passesDrawFilter` on the frontend) are marked at the
definition. One deliberate exception: the anonymise blur keeps the plain
rule, because un-blurring a person on a reviewer's say-so is the wrong
side to be wrong on. An above-threshold box a person pressed X on still
passes, so the grid and the exports keep showing that verdict.

**Scoped to the file's cards.** `on_visible_frame_of(file)`: every box
of a photo, and for a video the representative box of every track,
which `in_expanded_tracks` then carries to every box of that track. That
is the surface the Files viewer shows as bars and the surface
`recompute_file_verified` reads, so a sign-off can never be flipped
back by the next rollup. Signing off a 90-minute clip therefore verifies
every animal in it, which is why the Files viewer no longer puts it on
a key: since 2026-11-03 Enter and the letter keys act on what is on
screen (a photo's boxes, or the animals on the clip frame shown, each
through all of its frames) and the whole-clip sign-off is a button
behind a confirm that says how many would count as verified unseen
(`SignOffDialog`, also in front of the grid's bulk Verify when the
selection holds a clip). The picture moves on only when agreeing
(Enter, V) leaves every box on it checked (`settleAfter`): then the
viewer shows the next unchecked animal forward in time from the frame
on screen (`nextWaitingAfter`), so Enter after Enter walks a clip;
agreeing with boxes left on the picture selects the next of them, in
the order Tab walks (`visibleBoxes`, left to right); a correction (X,
U, R, M, 1 to 5, naming a drawn box) stays on the picture. "Checked" is
per animal (`waitingAfter`), since the box picked on a clip frame is
not its card. Until 2026-11-06 every verdict walked, and an X at the
end of a drop wrapped back to its first unchecked fish. The last
verdict on a file still signs it off; only agreeing also moves to the
next file. A photo is one frame, so the rule is the same. A box that
is not a card (an untracked row of a pre-tracking run) is neither
rejected nor verified.

**The reprocess side.** `update_database_from_smoothed_results` matches
JSON detections to rows by `file_path` + bbox + `frame_number` and
counts an unmatched one as an error. Rejected rows still match, so a
signed-off file reprocesses with zero errors, verified rows are skipped
(the verdict holds), and after an untick the machine simply relabels
them. The exemption in `postprocessing.py` (unmatched boxes on verified
files are not errors) stays for two reasons: databases checked before
2026-09-02 hold files whose weak boxes were deleted under the old
design, and a machine box a person moved or resized no longer matches
its JSON key either.

**A rejected box does not make a file look occupied.** The Files tab's
empty filter applies `is_a_real_detection()`, so a file whose only real
box was marked false reads as empty; verifying it rejects the weak boxes
beside the rejected one and leaves the rejected box, which is verified
and therefore never touched.

Tests: `tests/api/test_file_verify_rejects.py` (including the parity pin
that an auto-rejected box is field-for-field identical to a pressed X,
and the scope pin), `tests/api/test_files.py` (the bulk endpoint) and
the reprocess pair in `tests/integration/test_postprocessing_pipeline.py`
(`test_an_unticked_files_rejected_boxes_reprocess_cleanly`,
`test_a_discarded_box_is_not_reported_as_a_reprocess_error`).

## Undo puts back the before-state

Two rules, no exceptions, across the Labels page (both tabs, both detail
views, project and folder-run mode). **Unverify** removes the verified
flag from what was selected and nothing else: for a file, the file and
its boxes; labels stay. **Undo** puts back exactly what was there before
the last action, not the model's prediction.

The mechanism is a memento. Every undoable action
(`POST /api/detections/bulk-verify`, `/api/detections/bulk-relabel`,
`/api/files/bulk-verify`) answers with `before`, an `UndoSnapshot`
(`schemas/undo.py`) of the rows it is about to change, taken before it
changes them: per box the label fields, `classification_method`,
`category`, `verified` and `verified_at_utc`; per file `verified` and
`verified_at_utc`. The detection routes snapshot the touched boxes and
their files, because `recompute_file_verified` flips the file flag as a
side effect. `set_file_verified` builds and returns its own snapshot,
because only it knows which boxes a sign-off touches: the rejected weak
ones never leave it any other way. The client keeps the snapshot as its
undo entry (`frontend/src/components/verify/useUndoStack.ts`, one
history per tab, shared with that tab's viewer, cleared on tab switch)
and sends it to `POST /api/undo`. `crud/undo.restore` writes it back
verbatim, re-derives `observation_type` and the sequence MaxN, and commits
once. It never runs `recompute_file_verified`: the snapshot's file flag
is the truth, and the rollup would override it.

`label_taxonomy_id` is not in the snapshot. It is re-derived from the
label on restore (`_resolve_detection_taxonomy`, or `clear_classification`
for no label), the same single writer relabel uses, because the FK is
`ON DELETE SET NULL` and a custom label row can be gone by the time the
undo arrives. An action that cannot be undone (drawing or moving a box)
clears the client's history, so Cmd+Z never reverses an older, unrelated
change. The old `bulk-revert-to-original` route reset boxes to the
`original_*` columns, which lost every earlier human correction and could
not re-verify anything; it is gone, and the frontend's verify and
unverify calls all go through the bulk routes.

On a video the snapshot covers the whole track. A card verdict writes its
label to every box of its track (`apply_card_labels`), so bulk-verify
snapshots the expanded set (`_cascade`) before any write, and a file
sign-off snapshots every box of the file. Undo then puts a track back as
one; snapshotting only the ids sent left the siblings with the card's
label after an undo.

Tests: `tests/api/test_undo.py`, and
`frontend/src/lib/undo-snapshot.test.ts` for merging chunked snapshots
(chunks of 500 run sequentially, so a file shared by two chunks is
snapshotted before either changes it).

## Non-label classifications are kept as rejected rows

MegaDetector produces false positive boxes, and most classification models have a class for that: **the non-label classes** in `backend/app/ml/label_exclusion.py` are `bait`, `blank`, `empty`, `false detection`, `non-animal` (the MegaDetector false-positive class of MEWC models such as SOCAL-IRC-v3-6), `none` and `vide` (French for empty). Fifteen zoo models carry one.

**The rule:** a box whose top-1 classification is a non-label class is stored like any other box, with that label and the model's score, `verified = False`, `classification_method = "machine"`. That is the same row a person creates by pressing X on the Labels page (`mark_detections_false`, `crud/detection.py`), minus the verified flag, so nothing downstream has to know who rejected it:

- `is_a_real_detection()` keeps it out of every count, export and media output: `observation_type` (a file with nothing else reads `blank`), MaxN and the Counts page, the dashboard and every insight, the summary, counts, files and Camtrap DP tables, species folders, annotated copies, the folder-run summary's species count and the dashboard's per-class verification rows. `passesDrawFilter` on the frontend keeps it off every canvas.
- The Labels grid deliberately does **not** apply it. The box is a card like any other, sorted by its embedding next to its look-alikes, so a fox among a hundred rejected stumps is visible. Enter agrees with the model (the row becomes a human rejection), R rescues it. The progress bar counts it as a card to check, and the file as an empty one, so a file whose only boxes are rejections is on both tabs and counted on both; verifying either side cascades to the other (`get_label_progress`).
- The detections table and the recognition JSON carry the row with its label, so the recognition file is the complete record it promises to be, the way SpeciesNet's own output carries `blank`.

**Until 2026-09 these boxes were dropped at ingest** (`should_skip_detection`, since removed). That looked like a clean filter and was three bugs. It deleted the model's own evidence with no trace: no count, no warning, only a log line, and the recognition file that the docs call complete silently lacked every rejected box (Dan Morris, 2026-09-28: a 0.83 box ARC-ADS called "false detection" at 95%, present without a classifier and gone with one; on this machine one run had dropped 11,667 of 30,810 boxes). It made every reprocess report phantom errors, because `update_database_from_smoothed_results` counts a JSON box with no row as an error and the skipped boxes had no row. And it threw away smoothing rescues: phase 7 smooths the JSON after phase 6 loaded the database, so a lone "false detection" frame in a zebra burst was corrected to zebra in the JSON and then found nothing to write to. The smoother sees non-label classes as ordinary classes on purpose; they are not in its `other_category_names`.

User species exclusion is a separate path: `apply_label_exclusion_to_results` in postprocessing, which removes the project's `excluded_classes` and nothing else. The non-label classes are deliberately not in that set. They used to be, which was harmless while the ingest dropped such boxes and wrong once it keeps them: with rollup off the filter emptied the list (the next class sits far below `CONFIDENCE_SCALE_MIN`), the box came back unclassified, and a rejected stump counted as an animal. Pinned by `test_a_box_the_model_rejected_keeps_its_label_with_rollup_off`.

**An excluded class has exactly one owner per run, and it is never the sweep.** With taxonomic rollup on, the filter stays out of the way (`rollup_handles_exclusion=True`) and Path A in `rollup_single_detection` redirects an excluded top-1 to its nearest allowed ancestor, using the model's full classification list. With rollup off, the filter drops the excluded classes from every list before smoothing, so the next best included class becomes the label at its own score, no renormalisation. A list that empties, or whose best remaining class scores below `CONFIDENCE_SCALE_MIN` (1%, a score no slider can show; measured: a 99% cat left "snowshoe hare 0.3%"), leaves the box unclassified. Exclusion names match lowercase on both sides, as the rollup matches them. Until 2026-09-06 the filter deferred whenever a `taxonomy.csv` existed, whether or not rollup was on, so with rollup off nothing handled the excluded top-1: it reached the database and the final sweep in `update_database_from_smoothed_results` erased it. A user who selected one of a sex-age model's 87 classes lost 736 of 799 labels in one run, because the model's confident answer on every sharp photo was an excluded variant. That sweep still exists as a safety net and now logs a warning with its count; in a healthy run it finds nothing. When Path A finds no allowed ancestor, `apply_taxonomic_rollup_to_results` empties the box's classifications, so the box is unnamed before smoothing and the sweep has nothing to clear. Until 2026-11-30 it kept the raw excluded top-1, which the smoother could spread to neighbouring boxes before the sweep erased it. Pinned by the rollup-off and rollup-on pair in `tests/integration/test_postprocessing_pipeline.py`, and by `test_an_unticked_species_with_no_group_to_go_to_loses_its_name` in `tests/ml/test_taxonomic_rollup.py`.

**Observation type:** a file whose only boxes carry a non-label class gets `observation_type="blank"`. It is counted as a blank file on the dashboard and is reachable on the Labels page's Files tab with the Empty filter (see "Verifying a file rejects its invisible detections"). Each of those boxes is still a card in the Detections tab.

**Raw JSON preservation:** the JSON on disk (`results.json`) is never modified. It contains every detection with the model's own classifications, the non-label ones included.

**The rule is applied at read time, not at ingest.** "Mark false" writes `label = "false detection"` and deliberately leaves the detector's `category` alone (the category is the detector's and is never translated), while also setting `verified = True`, and a verified box always passes the threshold. So before the read-time rule existed the rejected box became the file's subject. Measured: the file exported `observation_type = animal` with `classification_label = false detection` beside it, and the Counts page grew an observation called "false detection" with a MaxN of 1.

Two places apply it, because they are two different queries:

- `strongest_passing_detection` (`ml/observation_type.py`) skips them, which fixes `observation_type` and therefore `files.csv`, folder placement and annotated copies in one move.
- `_is_a_real_observation` in `crud/sequence_observation.py` skips them in the MaxN query, which groups by `COALESCE(label, category)` in its own SQL and never goes through the function above.

**The row is kept, not deleted.** A human looked at that box and judged it. Keeping it preserves the undo stack on the Labels page, and keeps `addaxai-detections.csv` an honest record of what the detector found and what was rejected. A file sign-off keeps its rejected weak boxes for the same reason (see the section above); the difference is that those were never examined individually, so `threshold_or_verified` keeps them below the surface while a box someone actually pressed X on stays visible in the grid.

`tests/api/test_mark_false.py` pins it, including that a real animal beside a falsed box still names the file, and that all six non-label classes behave alike.

**Key files:**

| File | What it does |
|------|-------------|
| `backend/app/ml/label_exclusion.py` | `NON_LABEL_CLASSES` set, `is_a_real_detection()` and `is_non_label()` |
| `backend/app/ml/observation_type.py`, `backend/app/api/crud/sequence_observation.py` | The two read-time applications: what a file is, and what a sequence holds |
| `backend/tests/integration/test_non_label_kept.py` | The ingest keeps the row; the file still reads blank |

## Scanning a folder for media

Every scan goes through `walk_media_files` in `backend/app/services/folder_scanner.py`: the preview (`scan_folder`), the CSV import's per-row counts (`count_media_files`), and the analysis worker's input enumeration (`detection_worker.scan_folder_for_media`). One walk, one set of rules, so the input the user is shown and the input the detector reads cannot disagree. That drift is what once let a previous run's output folders get reprocessed.

**An unreadable folder must never be reported as an empty one.** `os.walk` defaults to `onerror=None`, which *discards* every error `os.scandir` raises and simply yields nothing for that directory. A folder we cannot list is then indistinguishable from a folder with nothing in it, and every caller says "0 images". `walk_media_files` passes an `onerror` that re-raises, so the failure comes out.

This is not hypothetical. A beta tester's external USB drive answered `0 images, 0 videos` for a path and then `8969 images` for the same path sixteen seconds later, with `[Errno 5] Input/output error` on that drive elsewhere in the same log. The scan spent five seconds failing (a real empty folder answers instantly) and reported the failure as an empty folder, so the user went looking for a problem in their data instead of their hardware.

**The worker is the reason this matters more than it looks.** A preview that under-reports is a confusing screen. A short list in `scan_folder_for_media` means MegaDetector runs over part of a folder, and the deployment is written to the database as complete, with no way to tell afterwards. Never catch the `OSError` there to "keep the run going".

**The cost, accepted deliberately:** one unreadable subdirectory now fails the whole scan instead of being skipped. That is the right side to be wrong on. The alternative is a partial ingest reported as a success, which "crash early and loudly" exists to prevent.

Where the error surfaces:

| Caller | What the user gets |
|---|---|
| `preview-folder`, `deployments/{id}/scan` | 403 with the permission wording for a denied listing, 503 with `FOLDER_UNREADABLE_DETAIL` ("the drive may have disconnected") for anything else |
| CSV import | The row is flagged `FOLDER_UNREADABLE`, never `FOLDER_HAS_NO_MEDIA`. Per row on purpose: one flaky folder must not throw away a CSV the user just filled in |
| Analysis worker | The job fails |

`FolderSelector.tsx` reads `error` off the scan query. Without that it falls through to its "No images found in this folder" branch and blames the user's data for a drive that did not answer, which defeats the whole fix.

Pinned by `backend/tests/services/test_folder_scanner_errors.py`, which makes a subdirectory unreadable with `chmod 000` and skips itself when that is not enforced (running as root), so it can never pass vacuously.

## What a file is about

One rule, everywhere:

> A file is its **single strongest passing detection**. Strongest is verified first, then detector confidence. `File.observation_type` is that detection's raw category; the file's folder is that detection's species if it has one, else its category. Nothing passes, the file is `blank`.

`backend/app/ml/observation_type.py` is the only implementation, and it is two functions: `strongest_passing_detection` picks the box, `derive_observation_type` reads that box's category. Anything needing another attribute of the deciding box calls the first one rather than re-deriving the ordering. The Files export does exactly that, carrying `detection_confidence` / `classification_label` / `classification_confidence` / the five taxon ranks / `scientific_name` / `common_name` off the same box `observation_type` came from. Note the consequence for `detection_confidence`: because the ordering puts verified first, it is the deciding box's score and not the file's highest, so it can sit below the project threshold and filtering a CSV on it drops verified files. Documented in `docs/docs/reference/exports.md` rather than solved with another column. The rule knows no category vocabulary, needs no classifier, and works for any detector.

**For a video, "its detections" means its cards.** The module itself is frame-blind: every caller passes it the file's *visible surface* first, via `on_visible_frame()` / `on_visible_frame_of()` in a query or `visible_detections(file, dets)` on a list already in memory. For a video that surface is one box per track, the representative box, whatever frame it sits on; a tracked clip is therefore named by its strongest track (a 90-minute drop with one 0.95 shark and a 0.3 fish reads `elasmobranch`), the same rule as a photo with several animals. The cover frame plays no part. A video with no tracks reads `blank`, which is the honest answer: no card in the Labels grid, no MaxN count, no crop. Its boxes, if any, are still in the recognition JSON. Migration `6f7a8b9c0d1e` backfilled existing videos under the older best-frame rule; `f769a2f4166a` then gave every such visible box its own one-frame track, so the rule needs no legacy branch.

**A sequence uses a different rule, on purpose. Do not unify them.** `build_sequence_primary_labels` in `postprocessing_outputs/separate_folders.py` picks a burst's species by the *most common* verified species, not by the strongest single box. That is not drift, and "fixing" it in either direction breaks something.

A file is one photograph: one look at the animal, nothing to average, so the strongest box is the whole of the evidence. A sequence is dozens of looks at the same animal walking through, and per-frame classification is noisy: one raccoon crossing a clip read as northern raccoon, american badger, american badger, blank, virginia opossum, northern raccoon, blank on seven consecutive frames (see "The best frame is the only frame a video detection can be shown on"). Taking the mode across those frames cancels that out. Taking the strongest box would let one lucky misread frame name the whole visit, on the surface the user actually sees, the folder on disk.

The reverse is worse. A file usually has one to three boxes, so a mode over them is close to a coin flip, and it would destroy the guarantee that `observation_type`, the label, the five ranks and the two names all come from one box, because you would have to pick a representative box for the taxonomy anyway.

The two never meet today: the sequence label is used only by `separate_folders` and its preview, only when `group_sequences` is on, and reaches no export. **If an event-level label is ever added to an export, revisit this**, because then two rules for "what is this about" sit side by side in one file and the difference has to be explained to users rather than only to maintainers.

**Why not a category priority.** Until 2026-07-31 this ranked categories instead (animal > human > vehicle), so one animal box at 0.21 beat thirty person boxes at 0.95. A test clip of a person in camouflage inspecting a camera produced 31 person boxes at 0.65 to 0.95 and one false-positive animal box that SpeciesNet called "chimpanzee" at 29%. Priority made the file an animal, that lone box was then the only labelled detection so it named the folder, and the run wrote `addaxai-media/chimpanzee/IMG_0001_still.jpg` containing a picture correctly labelled `Person 73%`. Ranking categories cannot be right when the thing being ranked is the detector's own guess about the category.

**The category is the detector's, and is never translated.** `Detection.category` and `File.observation_type` carry whatever the run's own `detection_categories` map said: `animal` / `person` / `vehicle` from MegaDetector, `shark` / `fish` / `turtle` from a detector that emits those. `json_pipeline` reads that map rather than assuming, and **refuses an id the run never declared** instead of defaulting it to `animal`, which is what silently turned every class of a non-MegaDetector model into wildlife.

**The one translation is Camtrap DP.** `observationType` there has a fixed controlled vocabulary (`animal`, `human`, `vehicle`, `blank`, `unknown`, `unclassified`) defined by the standard, not by us. `_obs_type_from_category` in `crud/export.py` is the only place a category is converted: `person` becomes `human`, and anything that is not a person, vehicle or blank becomes `animal`, which is where Camtrap DP puts all wildlife with the species in `scientificName`. Emitting a raw `shark` there would fail validation in the `camtrapdp` R package and in GBIF ingestion.

**Do not add a fifth category map.** There were four, all subtly different, and one Pydantic `Literal` that rejected any other detector's output at the schema boundary before the code that would have handled it ran. They are now one function plus the Camtrap boundary. If you find yourself writing `if category == "animal"`, you almost certainly mean **is this wildlife**, and there is one answer to that.

**Every detector declares its classes and its domain in the catalog.** `ModelManifest.domain` is `camera_trap` or `underwater`; it decides the track post-filter's values (see "Every video is tracked"), and the catalog test requires it on every detector like `classes`. Classifiers declare it too (all `camera_trap` today); embedders work on any crop and declare none. `ModelManifest.primary_class` names the one of those classes a species belongs to; a box drawn by hand takes it (see "Label taxonomy and the hierarchical filter tree"), and `primary_class_of` refuses a detector without one, by name. `ModelManifest.classes` is on all eleven: animal/person/vehicle for the MegaDetectors, `elasmobranch` for SharkTrack, `fish` for the Community Fish Detector variants. It exists because nothing else in the app knows what a detector finds until a run has produced it, and the label picker needs that before the first analysis. **Lookup and display only.** Nothing in the detection or ingest path reads it: a run's own JSON carries the authoritative `detection_categories`, and `json_pipeline` refuses an id that map never declared, so a stale entry can only show a wrong option in a picker and can never mislabel a stored box. `GET /api/projects/{id}/categories` is the only reader; installed manifests pick the field up on the next catalog sync, since `write_manifest` refreshes them in place. The values were read off the weights themselves and are pinned by `tests/ml/test_catalog_schema.py`, which also enforces that every detector has them (the schema cannot: it is shared with classifiers and embedders, which have none).

**The data type is the detector's domain, and nothing else.** The user answers "camera trap or underwater" once, on the first-run setup screen, and changes it in View → Data type; it is one device-global preference in localStorage (`frontend/src/lib/data-type.ts`, the same shape as `species-name-mode.ts`, reload on change). It does two things: it decides what setup installs (the detector and the environments, `routers/setup.py`, which is why `/api/setup/status` takes it), and it filters the model pickers of the three setup forms, which carry no toggle of their own (`fitFormToDataType` swaps a restored model that does not fit; the duplicate dialog filters by the source's detector). There is no project column: a project's type is read from its detector, so the two cannot disagree, and a *new* run or project starts on the preference. An existing project or resumed run always shows its own type, or its picker would hold a detector the filtered list does not contain. A stored column is the right move only once something needs the type apart from the detector, such as per-drop rates instead of trap nights; it would be backfilled from the detector's domain. The filter is not cosmetic: classification runs on every box that is not a person or vehicle and a top-1 "blank" skips the box at ingest, so a camera trap classifier on SharkTrack's boxes drops sharks silently. `_refuse_mixed_domains` in `routers/projects.py` therefore refuses that pair with a 400 on create, update and duplicate, for every path the forms do not cover (stale last-used settings, the API). It skips a model that is not installed or declares no domain, so it can never block a valid project. A duplicate always keeps the source's detector for the same reason, settings copied or not. Pinned by `tests/api/test_project_data_type.py` and `test_duplicate_without_settings_keeps_the_detector`.

**A detector the package cannot name also declares `class_mapping`**, which answers a different question: not what it finds but **which id it emits for each class**. `{"0": "elasmobranch"}` on SharkTrack, and on nothing else, since the MegaDetectors' classes the package knows and RF-DETR carries its names on the detector object. Unlike `classes` this one **is** read by the detection path: it is handed over as `--class_mapping_filename`, so it decides the ids the run reports. The ids are the model's own, from zero. Never give one to a MegaDetector: the flag also switches the package to native class indices, which would turn its output categories from `1/2/3` into `0/1/2` and disagree with every stored `results.json` and with Timelapse. `ml/inference/class_mapping.py` writes the file for both the image and the video path, so those two cannot drift, and the catalog test pins the mapping's names against `classes` in id order so those two cannot either.

The two overlap in their names, and that is deliberate rather than duplication. They are asked at different moments by different code, a mapping is needed by one model in eleven, and a single field would have to mean both "the list a picker shows" and "the ids inference reports". One rule you can state in a sentence, with a test holding the halves together, beats a field whose shape changes per model.

**Person and vehicle are not wildlife. Every other category is.** `is_wildlife(name)` and `is_wildlife_category(column)` in `ml/label_exclusion.py`, two lanes over one `NON_WILDLIFE_CATEGORIES` frozenset, the same shape as `is_a_real_detection` beside them and pinned by the same kind of parity test. A closed list of what is *not* wildlife, because a detector we have never seen ships classes we cannot enumerate and counting one of them as wildlife is the harmless direction; if one ever emits a `boat`, that is one more entry in one frozenset.

Until 2026-09-11 about twenty places asked `category == "animal"` instead, and a shark was therefore neither wildlife nor a person: `GET /deployments/{id}/info` reported `animal: 0` and no top species beside eight observations, the dashboard collapsed every marine species into one `elasmobranch` bar carrying another species' taxonomy id, `_species_label` exported the category in place of the species, and Camtrap DP wrote 701 media observations with no `scientificName` while the sequence row for the same species carried one. The three remaining literal comparisons are deliberate: the anonymise blur asks for `person`, Camtrap DP translates `person` to its fixed `human` vocabulary, and the deployment and site counters count persons and vehicles as themselves.

`observation_type` is denormalised, so it is recomputed at ingest, after postprocessing, on any detection edit, and on a project threshold change (`recount_for_new_threshold` in `crud/file.py`, only for the files with a box between the old and the new value). A rule change therefore needs a data migration; `5e6f7a8b9c0d` is the worked example, with its data test in `tests/db/test_migration_data.py`.

## Export tables carry their context

Counts, detections and files repeat the identity of their parents on every row: the site (`site_name`, `latitude`, `longitude`, `site_tags`), the deployment (`deployment_id`, its dates, its tags), the sequence (`sequence_id`, start, end), and on a detection row also its file (`file_id`, `relative_path`, `datetime`, pixel size; the absolute path stays on files.csv, because repeated per box it nearly doubled detections.csv for a value the relative path already gives). Same columns, same order, built by `_site_cells`, `_deployment_cells`, `_sequence_cells` and `_file_cells` in `crud/export.py`. The ids stay, so a join still works for whoever wants one.

The tables were tidy until 2026-09: time and place lived in files.csv and deployments.csv only, and everything else joined on an id. In one month four users wrote in with the same problem in different words (coordinates on species rows, capture time and pixel size on box rows, "what is in this file", the AI count next to the human count): the column they needed was in the other file, the join key was a UUID, and they work in Excel, not in R. Tidy was the right shape for the wrong audience.

The rule that decides what goes on a row, so the next request is judged rather than debated:

1. **Parent context travels down.** Anything that identifies a row's site, deployment, sequence or file may be repeated on the row. Parents are few and stable, so the repetition is cheap and never ambiguous.
2. **Child aggregates travel up only when fixed and bounded.** `trap_nights` on a count row is one number with one definition. "The species in this sequence" as a list is not, and stays in the Counts rows.
3. **One block, one order, everywhere.** A new context column goes into the shared header lists and the shared helper, never into one builder.
4. **Names read without a lookup.** The exports write `Vulpes vulpes` where the app shows `V. vulpes` (`_export_scientific_name`). The stored `scientific_name` is unchanged and stays the app's source of truth; only rows with both genus and species are ever abbreviated, so only those are rebuilt.

Two tables do not follow the rule on purpose. Deployments and Summary are the parent tables themselves and keep their own shape. Camtrap DP is a standard read by software and keeps its fixed columns, apart from the full name.

Folder runs drop the site and deployment part of the block (`OMITTED_COLUMNS` in `postprocessing_outputs/_table_columns.py`): a folder run has no site and one synthetic deployment. The sequence part stays.

Adding a context column moves every column after it. A script that reads by position breaks once per change; `docs/docs/reference/exports.md` tells people to read by header name, and the release note says when the order changed.

## Paths to user media are never resolved

One rule:

> A user media path is `deployment_folder / <the JSON's relative "file" entry>`, in the form the user picked. Never call `resolve()` on it, and never `relative_to(deployment_folder)` to get the relative part back: the JSON entry already is it.

`Deployment.folder_path` is stored exactly as picked (the folder picker, the CSV import's `normalize_folder`, the worker's `Path(entry.folder_path)` all leave it alone), and `File.file_path` is built from it by `load_json_to_database`. Every place that later compares the two therefore holds by construction: `startswith`, `relative_to`, the postprocessing lookup key, the split-into-children rewrite.

**Why `resolve()` is the enemy here.** On Windows, `Path.resolve()` expands a mapped network drive or a `subst` drive to its UNC target (CPython bpo-37993, since 3.8): `U:\cameras\...` becomes `\\192.168.2.245\Imagery Storage\cameras\...`. The deployment folder is never resolved, so a resolved file path is not under it any more. Measured on a beta tester's Windows machine (2026-08-20): every deployment holding a video failed in classification with `ValueError: '\\192.168.2.245\...\04270001.AVI' is not in the subpath of 'U:\...'`, while photos on the same drive worked. Only video paths reach a `relative_to`, so the user read it as an AVI problem and found a forum thread about an unrelated, already fixed AVI crash. Three sites had that exact shape (`json_pipeline.py` in the classifier path and at DB load, `best_frame.py` in the no-classifier path).

**The crash was the visible half.** Because `File.file_path` was written from the resolved form, on such a machine no file row started with `Deployment.folder_path`, and eight `relative_to` consumers catch the `ValueError` and degrade silently: folder verification (`crud/deployment.py`) skipped every sample and reported the folder valid, relink rewrote the folder pointer and left every file row stale, species folders (`separate_folders.py`) flattened the user's subfolders, and the Files export fell back to bare filenames, which collide across cameras. Removing the `resolve()` fixes all of it at once, which is why this is a rule and not a patch on three lines.

**Sites that resolve both sides are fine and are left alone**: `recognition_json.py` and the preview endpoints in `routers/deployments.py` resolve the file and the folder together, so they can never disagree. App-internal paths (models dir, backups, environments) are not user media and are unaffected.

**On macOS and Linux this changes one thing**: a deployment folder reached through a symlink now stores the symlink form, not the target. That is the same rule and matches what `normalize_folder` already promised.

`tests/ml/test_media_paths_never_resolved.py` and its integration sibling pin it with a symlinked deployment folder, which diverges under `resolve()` exactly like a mapped drive, and a guard that fails when `.resolve()` reappears in the four files that produce or compare the stored form. The real thing is checked by hand on Windows: `subst U: C:\some\folder`, pick `U:\...` in the app, analyse a few videos.

## Translations

The app can be shown in several languages. The choice belongs to the device: View → Language, or the dropdown on the setup page. Who never chose one gets the computer's language when the app has it, otherwise English.

**The rules**

- English is written in the code, next to the call. There is no English file to edit.
- A text without a translation shows English. A missing translation is never an error and never blocks a commit.
- You never edit a translation file during normal work. `scripts/update-translation-files.sh` does that before a release, run by the `translation-partner` skill, so the files change in one commit and a changed English text is found again.
- Words for the field (site, deployment, trap night) are in `glossary.csv`.

**Not translated:** backend error messages (`detail=`), log lines, file names, export columns and their values, Camtrap DP words, species names, the descriptions of the models, words a user types to confirm (RESET), and text a user typed.

**How to write a text**

```tsx
import { t } from "i18next";
import { Trans } from "react-i18next";

t("sites.empty.noMatch", "No sites match your search.")
t("sites.add.failed", "Could not create site, {{reason}}", { reason })
t("sites.field.count", {
  count: n,
  defaultValue_one: "{{count}} site",
  defaultValue_other: "{{count}} sites",
})
<Trans i18nKey="setup.help" defaults="Read the <guide>guide</guide> first."
  components={{ guide: <a href={url} /> }} />
```

- **Always `t` from `i18next`**, in a component and outside one. Not `useTranslation`: a change of language reloads the page, so a hook adds nothing but a dependency for every `useMemo`. Text at module level works too, because `main.tsx` loads the language before it imports the app. Never import `App` or a page from `main.tsx`.
- **Keys** are fixed names, `page.area.text`, at most three parts. Words many pages use in the same role are under `common.`. Never build a key from a variable, the tool cannot find it then.
- **One sentence, one text.** Never glue a sentence from pieces, the word order differs per language. A shared component gets whole texts, never a word such as `noun="site"` (see `CsvImportTexts` for the pattern).
- **A plural** has `count` and one default per form. Write `count` out in the call, the tool does not see it in a spread. `{{count}}` prints the bare number. For "1,234" pass the written number as a second value.
- **A sentence with a link or bold part** is a `<Trans>` with `defaults`. Never put the text between the tags: a changed English text is then not found. A name from a user goes in as an element in `components`, so it is never read as markup. Do not name a tag `link`, `source`, `img` or another tag that HTML closes by itself: the words fall out of it. A plural in a `<Trans>` takes `count`, `defaults` (the other form) and `tOptions={{ defaultValue_one, defaultValue_other }}`.
- **Never compare on a shown text** or store it. Give it an id, the text changes with the language.
- **Detector classes** ("animal", "fish") are stored in English and shown through `className` (`lib/class-name.ts`).
- **Dates and numbers** go through `lib/datetime.ts`, `lib/auditTime.ts` and `lib/numbers.ts`. They take their locale from `formatLocale()` (`lib/locale.ts`): the language of the user, the region of the computer.

**Finding what was forgotten.** `npm run lint` reports text that is not in `t()`. A string counts as text when it has more than one word or starts with a capital, so one lowercase word slips through. Class names in a constant go through `cn()`, which the rule skips. For the rest, run `localStorage.setItem("fake-language", "1")` in the console of `npm run dev` and reload: every text that goes through `t()` shows in brackets and 40% longer. Text without brackets was forgotten, and a text that does not fit will not fit in German either.

**Where it lives.** `frontend/src/locales/languages.json` is the list of languages, also for Electron and the docs site. `frontend/src/locales/<code>/translation.json` holds the texts. `en` is generated for translators and never loaded by the app. `lib/i18n.ts` loads the chosen language, one file.

**Electron** reads the same files for the menu, the native dialogs, the splash and the startup error page (`electron/src/language.ts`, same `t()` with the same rules). The page picks the language and reports it over `menu:language`; the main process keeps a copy for the moments without a page and rebuilds the menu. Electron's built-in items (Copy, Reload) are English only, so each has a label of ours beside its `role`. There is no lint for this side: check the menu and the dialogs when you add a text. Pinned by `electron/tests/language-menu.spec.ts`.

**Progress lines of the backend** are written with `progress_text("code", "Text {value}", value=...)` (`app/core/progress_text.py`). It is the English string, for the log and `--setup`, with a code on it. `frontend/src/lib/progress-text.ts` holds the text per code. `tests/test_progress_text.py` fails when the two differ. A plain string, such as a raw line of pip, is shown as it is.

**Downloads and exports are the same in every language.** A shown text never goes into a CSV, so the label and site names for a file come from `csvLabelNames` and `namesOrAll`, not from what is on screen.

**Adding a language.** First the words, then the texts. Add a column to `glossary.csv` and a line in `languages.json` (a BCP 47 tag), and run the `translation-partner` skill. It fills the glossary, stops so a speaker can look at the words, and makes the texts in a second run.

**Checks.** `npm test` in `frontend/` reads every translation file: it must parse and keep the placeholders and tags of the English. An empty text is fine.

The files are standard i18next JSON, which Weblate reads, so moving to a translation website later needs no change in the app.

## Datetime conventions

There are two kinds of datetimes in this codebase and they must never be mixed in arithmetic or comparison:

1. **Observational datetimes** are naive wall-clock time at the camera, in the project's local camera timezone (`Project.timezone`). They come from EXIF `DateTimeOriginal` on images or exiftool `QuickTime:CreateDate` and friends on videos, and are stored verbatim: no conversion, no offset attached at rest. Columns: `File.captured_at_local`, `Sequence.sequence_start_local`, `Sequence.sequence_end_local`, `Deployment.start_date_local` (Date), `Deployment.end_date_local` (Date).

2. **Audit datetimes** are tz-aware UTC, written via `datetime.now(UTC)` (never the deprecated `datetime.utcnow()`). They record when the server did something: row creation, job scheduling, human verification, folder re-link. Columns all end in `_utc` and are typed `DateTime(timezone=True)`, e.g. `Project.created_at_utc`, `Project.updated_at_utc`, `File.verified_at_utc`, `Detection.verified_at_utc`, `Job.started_at_utc`.

| Type | Naming | SQL type | Write site | Tz |
|------|--------|----------|------------|-----|
| Observational | `*_local` (or `*_date_local`) | `DateTime` / `Date` | EXIF / exiftool / sequence clustering | camera local, naive |
| Audit | `*_utc` | `DateTime(timezone=True)` | `datetime.now(UTC)` | UTC, tz-aware |

**Wire format.** Observational datetimes are serialized to the frontend as ISO 8601 with the UTC offset that applies to the project's timezone on *that file's local date* (so DST is resolved per-file). The field serializers live in `backend/app/api/schemas/file.py`, `sequence.py` and `label.py`; they read the active project timezone, which the endpoint sets with `set_active_project_timezone(tz)` once it knows the project. The helper `app.utils.datetime_serialization.to_local_iso_with_offset` does the actual formatting. Audit datetimes serialize naturally because they're already tz-aware.

**The timezone is a per-request object, so endpoints stay plain `def`.** FastAPI runs a `def` endpoint in a worker thread with a copy of the request's context, and serializes the response on the event loop. A value set with `ContextVar.set` in the thread stays in the copy, so the serializer used to see UTC, and these endpoints had to be `async def`, which put their queries on the event loop (see "Endpoints and the event loop"). Now a middleware (`start_request_timezone`) puts a fresh holder object in the `ContextVar` before every request, and `set_active_project_timezone` writes into that object. The thread's copy points at the same object, so the serializer sees the zone. Outside a request (the Camtrap worker, a unit test) the setter makes its own holder. Pinned by `backend/tests/api/test_datetime_wire_format.py` and `tests/unit/test_datetime_serialization.py`.

**Frontend rendering.** The UI must always show the camera's wall-clock time, not the viewer's browser-local time. `new Date(iso).toLocaleString(...)` parses the ISO string to an absolute UTC moment and then converts to the *viewer's* timezone, which silently shows wrong hours for any user not in the project's tz. Use `formatCameraDate` / `formatCameraTime` / `formatCameraDateTime` from `frontend/src/lib/datetime.ts` instead. They strip the offset and render the local components verbatim (locale-aware via `Intl.DateTimeFormat` with `timeZone: "UTC"` after the strip).

**Missing capture time is tolerated, not fatal.** `backend/app/ml/json_pipeline.py:load_json_to_database` reads each image's `DateTimeOriginal` (images) or exiftool `QuickTime:CreateDate` (videos). A file with no extractable timestamp is ingested with `captured_at_local=NULL` and recorded in `PipelineResult.skipped_missing_timestamp`; the worker logs the count and the job still succeeds. These files drop out of time-based features (sequences, trap nights, activity, trend charts) but are still detected and classified. This holds in both folder-run and project mode; neither rejects a deployment for missing dates. We never substitute `datetime.now(UTC)`, and we never reach for `fromtimestamp(mtime)` on our own: both silently lie about when the animal was actually there.

**The one mtime exception is explicit, per folder, and never silent.** Some cameras write no capture date anywhere. A Browning MJPG AVI is the worked example: the RIFF container has no `LIST INFO` chunk, so no `IDIT` or `ICRD`, nothing is embedded in the frames, and the date exists only burned into the pixels and in the filesystem timestamp. On the SD card that timestamp is right. Copied, it is not: the same test file read `09:55` on the card and `15:55:26 CEST` after a transfer, and a plain `cp` reset it to the day of the copy. Only the person holding the card can tell which, so it is their decision and not ours.

`DeploymentQueue.use_file_mtime_fallback` records that decision. The rules, all of which matter:

- **Offered only when there is no alternative.** The folder scan surfaces the checkbox only when `missing_datetime` is true, i.e. it found no capture date at all.
- **The user sees the result first.** `scan_folder` computes `mtime_start_date` / `mtime_end_date` over *every* media file (a `stat()` is not an EXIF decode) and only when the metadata pass came back empty, so those two fields are non-null exactly when the opt-in is shown. That displayed range is the whole safeguard: there is no heuristic behind it, and a folder copied last week reads as this week.
- **It fills gaps, never overrides.** `_resolve_capture_timestamp` puts mtime dead last, after the `addaxai-` filename marker. That ordering is load-bearing, not stylistic: `file_mtime_datetime` succeeds for every readable file, so anywhere earlier it would shadow every source below it.
- **One helper, three call sites.** `app/utils/media_dates.file_mtime_datetime` is used by the scanner, by `GET /api/deployments/file-datetime`, and by the ingest. The probe endpoint matters more than it looks: without it the Adjust-dates modal shows "unknown" for every file in such a folder and the offset can never be worked out.
- **The clock is the user's computer, not `Project.timezone`.** `fromtimestamp` gives the naive local time the OS file browser shows, which is exactly what the preview showed before they ticked the box. The preview endpoint takes a path and knows nothing about a project, so it could not do anything else even if we wanted to. A user whose cameras ran on another clock corrects the whole-hour shift with `datetime_offset_seconds`, which applies downstream of resolution and so lands on these values for free.
- **Nothing records that a date came this way.** Deliberate, and the main cost of the design: once ingested these are indistinguishable from camera dates. The only trace is one `logger.info` counting them per run, which is why that line stays even though it looks redundant.

This does not reinstate what commit `b9f23739` removed. That was an automatic mtime path plus a three-hour minimum-span heuristic guessing whether to trust it. The rule here is "never mtime unless the user looked at the result and said yes".

Fix the source data instead where you can. camtrapR's `fixDateTimeOriginal` writes a real `DateTimeOriginal` with exiftool and is the better answer, except exiftool refuses to write AVI at all, which is what forced this.

**Project timezone.** `Project.timezone` is a required IANA string (`"Europe/Amsterdam"`, `"UTC"`, `"Etc/GMT-3"`, etc.) describing what clock the cameras were configured to. The `TimezoneSelect` combobox in `frontend/src/components/ui/timezone-select.tsx` exposes both DST-aware regional zones and fixed-offset `Etc/GMT±N` zones for cameras set to "local winter time" (no DST). Used by the activity-pattern sun overlay (astral) and any future camtrap-dp export. Never used to convert stored datetimes.

## Sequences and independent events

Two units, where there used to be one "event" doing both jobs. That one unit made a time-lapse camera's whole folder a single group (three photos every five minutes never leave a 30-minute gap: 24,000 photos became 4 events of days), and it meant a new interval reset confirmed counts. The split is what Wildlife Insights, Agouti, TRAPPER and WildTrax do (a short stored sequence) and what camtrapR, wildrtrax, Camelot and Animl do (independence per species per station, computed afterwards).

**A sequence is stored.** It is the card on the Counts page and the thing a count is confirmed on (`sequences`, `sequence_files`, `sequence_observations`).

- One rule, `cluster_files_into_sequences` in `services/sequence_clustering.py`: bucket a deployment's files by folder, sort by time, start a new sequence where a file starts more than `SEQUENCE_GAP_SECONDS` (120) after the sequence so far ended. A video ends at its start plus `File.duration_seconds`, so the GoPro chapters of one drop are one sequence; a photo has no length. Blank files are in it. A file without a capture time is a sequence of its own.
- The gap is a constant, not a setting, and nothing a person or a model decides moves a boundary: not the independence interval, not a threshold, not a label. That is what makes the unit safe to confirm counts on.
- Sequences are built at the end of an analysis (that deployment only, so adding a folder never regroups the rest of a project), by a reprocess (the whole project), and when a deployment's paired-cameras flag or camera offsets change.
- **A regroup never cuts a group somebody worked on.** Where the rule would only split an old group that is confirmed or has a manual count, sex, age or behaviour, the group is kept whole (`_keep_worked_on_whole` in `crud/sequence.py`), and the carry by file set then keeps the work. A merge, or a group whose files changed, resets as before. A note alone does not protect a group; notes are copied to every part anyway.
- `Sequence.camera_key` says which camera of the deployment the sequence is from: the folder of its files, or `""` when the deployment's subfolders are paired cameras. One definition, `camera_key` in `sequence_clustering.py`, also used to fill existing rows in migration `d9f1b3c5e7a1`.

**An independent event is computed.** It is what every statistic counts, and it is never stored as a grouping (`api/crud/independent_events.py`; the cache that makes it fast is described under "The independent events cache").

- Per species, per camera: a sequence joins the running event of its species when it starts no more than `Project.independence_interval` after the previous one of that species ended. The rolling rule, camtrapR's `deltaTimeComparedTo = "lastRecord"`. Interval 0 makes every sequence an event.
- The event's count is that of its highest sequence, never a sum, and its sex, age and behaviour rows are that same sequence's rows. Nine sequences of 5 deer and one of 10 are one event of 10.
- The event starts when its first sequence starts. A date window keeps an event by its start, so it never counts in two windows.
- A statistic joins `independent_events(db, project_id)` with `speaks_for(ie)` and then sums `effective_count` or counts distinct `ie.c.event_id`. The dashboard, species bars, activity clock and overlap, trend, species rates, map, demographics, the project, deployment and site totals and the export Summary all do. Do not sum `sequence_observations` directly in a statistic: an animal that lingers would count once per sequence.
- Stored sequences are what the Counts page, its filters and counts, the `sequence_count` of the info sheets and the per-row export tables show.

**Changing the interval needs no reprocess.** It regroups nothing: the next statistic applies it. It is not part of `compute_postprocessing_settings_hash`, and the frontend does not list it in `REPROCESS_TRIGGER_FIELDS`.

**Data from before this change is left as it is.** No migration regroups it. An old 30-minute group is one long sequence to the rules above, and two old groups are always more than the interval apart, so every sum is what it was. What differs:

- The Events tile and frequency above species rank count an event per species, so an old group holding two species counts twice there.
- Lowering the interval does not split an old group; raising it works.
- Old groups become sequences at the next reprocess, except the ones somebody worked on, which stay whole. To regroup those too: Reset the card on the Counts page, then reprocess.

**Exports.** The tables carry `sequence_id`, `sequence_start` and `sequence_end`, and Counts has one row per sequence and cohort. Summing its `count` column gives more than the app shows when an animal is in several sequences of one event; the Summary's `n_events` and `n_individuals` are the app's numbers. Camtrap DP writes the sequence as `eventID`, which is that standard's name for it.

Tests: `tests/unit/test_sequence_clustering.py` (the gap, video ends, a day of time-lapse), `tests/test_max_n.py` (the never-cut cases), `tests/api/test_independent_events.py` (the rule), `tests/api/test_statistics_independent_events.py` (each statistic reads it).

## Observation cohorts

A row in `sequence_observations` is one cohort: a species in a sequence, a count, and optional `sex`, `life_stage` and `behavior`. Free text is `Sequence.notes`, one per sequence: a remark is about the visit, and one box per sequence beats one per row. Several rows per species per sequence are allowed since migration `a1b2c3d4e5f7`, which dropped `uq_sequence_obs_sequence_taxonomy`. The AI seeds one row per species with the demographics empty; a person sets them on that row in place, or presses Split (source minus one, new human-only row at one) and sets them per row. Every aggregate sums `effective_count` over rows, so the species total is the sum of its cohorts. A statistic sums the rows that speak for an independent event (see "Sequences and independent events"); within one sequence it is every row.

**The rebuild carries the human layer by a seed rule.** `calculate_max_n_for_sequence` deletes and recreates a sequence's rows on every Labels-page edit, threshold change and regeneration. Per species, the *seed* is the prior AI row (`max_n > 0`), else a human-only row without demographics (a species added by hand that the AI now finds merges into the AI row, as before). The new AI row takes the seed's `human_count` and three demographic fields. Every other prior row a person touched (a `human_count`, or demographics on an AI row whose species the AI no longer sees) is recreated as a human-only row (`max_n = 0`, the count becoming a human count), split-off cohorts and duplicates included. Rows with demographics are never seeds, or "these 2 are juveniles" on an AI row would become juveniles plus a fresh unknown AI row after the next relabel. `PriorObs` (`crud/sequence_observation.py`) and `_snapshot_sequence_carry` (`crud/sequence.py`) snapshot the same fields for regeneration, and `deployment_split.py` copies them; forget one and a cohort silently loses its demographics on that path.

**What unconfirms.** `Sequence.confirmed` clears when the multiset of `(species, sex, life_stage, behavior, effective_count)` changed, in the rebuild and in `set_observation_attributes`. A note does not: it is commentary, not the observation, and Reset to AI leaves it alone too.

**Notes survive a regroup, counts do not, on purpose.** A count is a claim about one exact file set, so `generate_sequences_for_project` carries counts and the sign-off only onto a new sequence with the same files; a merged sequence gets the AI's numbers back. A group somebody worked on is never split in the first place (see "Sequences and independent events"). A note is text nobody can rebuild, so `_RegroupCarry.inherited_notes` gives every new sequence the notes of every old sequence it shares a file with: a split copies the note to each child, a merge joins them in time order, one per line. Misplaced beats lost. Deployment split copies the note to each child the same way.

**NULL means unknown, never a stored `"unknown"`.** Camtrap DP's `sex` and `lifeStage` enums have no such value (AddaxAI-Connect stores the literal and its exports fail the enum), every query would special-case it, and it is what turned a defaulted field into silent data loss over there. The vocabularies live once in `app/core/observation_attributes.py` and the API validates against them; `frontend/src/lib/observation-attributes.ts` mirrors them for the dropdowns, the same pairing as `confidence.py` / `confidence.ts`. `behavior` is free text in the standard; the fixed list is a product choice, kept identical to Connect so the two products' exports share a vocabulary.

**Order is rowid.** The rows have no timestamp and random ids, so `_rows_in_stored_order` reads them by SQLite rowid and the rebuild reinserts them in that order. That is what keeps the cohorts of a species where the user left them through a relabel. `list_sequence_observations` sorts species by AI MaxN and keeps rowid order inside a species.

Exports: `counts.csv` has one row per cohort with `sex`, `life_stage`, `behavior` and `sequence_notes` (repeated per row) after `count`; Camtrap DP's event rows fill `sex` / `lifeStage` / `behavior` from the row (the model's variant wins when both speak) and put the sequence's note in `observationComments` of each of its rows, since the standard has no event-level comment. Pinned by the cohort tests in `tests/test_max_n.py`, `tests/api/test_sequences.py`, `tests/api/test_export.py` and `test_a1b2c3d4e5f7_allows_two_cohorts_of_one_species`.

## Paired cameras

Dependent cameras, where one animal triggers more than one camera (facing pairs on a trail, both ends of a wildlife bridge; Camera Base's "station with two cameras"), are **one deployment** whose parent folder holds one subfolder per camera, with `Deployment.paired_cameras` on. There is no cross-deployment sequence model and no pair table; the feature is one boolean read in two places:

- `services/sequence_clustering.cluster_files_into_sequences(files, *, paired_cameras)`: with the flag off, files bucket by parent folder before the time-gap split (a mixed backlog in one deployment never bridges SD cards); with it on, the whole deployment is one bucket, so an animal seen by both cameras is one sequence with the frames of both in time order. The flag has no default: every caller (sequence generation, `build_smoother_input`) states it from the deployment row, so Sequence rows and the smoother cut at the same places. One exception, left on purpose: a group kept whole by the never-cut rule is still smoothed in its 2-minute parts, so a reprocess can change a label that the old 30-minute smoothing had corrected, which adds a species row and clears the card's confirmation (the count stays). Smoothing by who confirmed what would make two equal bursts smooth differently. A paired deployment's sequences get `camera_key` `""`, so the independence interval treats both cameras as one too.
- `crud/trap_nights.py`: with the flag off, one interval per subfolder, summed (ten parallel cameras bundled as one deployment = 10 x 90), except that a camera's rollover folders under one parent (`100RECNX` ending on the day `101RECNX` starts) are joined into one session; with it on, one interval from first to last capture (two cameras for 90 days = 90). The timeline reads the same intervals, so a paired deployment is one bar and one concurrent camera.

Everything else follows without change: the deployment has one results JSON, so the MegaDetector sequence smoother sees both cameras under one `seq_id`; `calculate_max_n_for_sequence` takes the maximum count in any single file, so two views of the same animal do not add up (the camtrap DP advice for paired cameras); export has one `deploymentID`. Camtrap DP defines a deployment as one camera, so a paired deployment writes `paired_cameras:true` into `deploymentTags`.

The flag is chosen on the queue entry (form checkbox or the `paired_cameras` CSV column) and copied onto the deployment by the worker, like `datetime_offset_seconds`. Editing it later goes through `crud/deployment.update_deployment`, which regenerates that deployment's sequences at once (`generate_sequences_for_deployment`, carrying confirmed counts by file set exactly like a project-wide regeneration) and clears `Project.postprocessing_settings_hash`, so `needs_reprocessing` is true until a reprocess re-smooths on the new grouping. The Edit deployment dialog starts that reprocess itself right after the PATCH (`startReprocessIfNeeded`, same job and `ApplySettingsModal` as saving analysis settings), so the user never has to remember it. An API caller that flips the flag without reprocessing leaves the labels smoothed on the old grouping until the next reprocess or analysis. A split of a paired deployment gives children with the flag off, since a child is one subfolder.

**Per-camera clock offsets.** `Deployment.camera_offsets` (and the queue copy) is `{"<subfolder>": seconds}`, added on top of `datetime_offset_seconds` for files whose first path segment under the deployment folder is that key. Root files get only the base. Both are baked into `File.captured_at_local` at ingest in `json_pipeline`. Editing goes through `update_deployment`: per camera delta, `_apply_offset_shift(..., path_prefix=<folder>/<cam>/, shift_sequences=False)` (exact `substr` prefix, not `LIKE`: `_` and `%` are wildcards), then the deployment's sequences are regenerated and the hash cleared, like a `paired_cameras` change. A removed key is a delta back to zero, so unpairing (the dialog sends `{}`) un-shifts. Keys are subfolder names and survive a relink. A split child folds its camera offset into its own `datetime_offset_seconds` and gets `{}`. The API refuses offsets on an unpaired deployment. The sequence detail route sets `FileWithDetections.camera` (None for root files and unpaired deployments) for the filmstrip badge.

Not built, on purpose: per-camera statistics inside a paired deployment, and Camera Base's left/right flank tagging.

## Rates are scaled in one place

A rate is observations (or events) over trap nights, times a multiplier: the user's rate unit, 1, 7, 30 or 100 trap nights, picked under View → Rate unit. The backend and the exports always speak per 100 trap nights (`rate_per_100`, `observation_rate_per_100_trap_nights`, `detection_rate_per_100`) and never learn the unit. `frontend/src/lib/trap-night-rate.ts` is the only place that scales, rounds and names a rate: `rateValue` for a count and its effort, `rateFromPer100` / `describeRatePer100` for a backend rate, `formatRate` and `rateLabel` for the text, `formatRateShort` where the full text does not fit (the cluster bubbles on the Map). A component that writes its own `* 100` or "per 100 trap nights" is a bug.

Each unit has its own number of decimals (4, 3, 3, 2), so a rare species does not show as 0 per trap night. Map colours are computed from `rate_per_100` against the p66 of the visible sites, so the unit cancels out and the colours never change with it. The unit is a device-global display preference like species names (localStorage, reload on change), not a project setting: it changes no result, and exports stay comparable whatever the reader picked.

## Trend and Species rates: the site is the sampling unit

Every other rate in the app is pooled: all observations over all trap nights. A pooled rate cannot say how certain it is. The Trend and Species rates pages (`pages/TrendPage.tsx`, `pages/SpeciesRatesPage.tsx`, `crud/rate_trend.py`) take the site as the sampling unit, the usual answer in camera trap work: one rate per site, then the mean across sites with its SD and a 95% confidence interval, `mean ± t(n - 1) × SD / √n` (`app/core/rate_statistics.py`). It was asked for by DOC New Zealand, whose camera trap catch index prescribes exactly this, but nothing in it is specific to them: their 5-minute visit is the independence interval and their rate per week is the rate unit.

The rules, each pinned in `tests/api/test_statistics_trend.py`:

- **A site with effort and no observations is a rate of 0.** Leaving it out is the easy mistake and inflates every mean.
- **In a period of the chart a site counts when it was active on at least 80% of the period's days** (`MIN_ACTIVE_SHARE`). Cameras rarely start or stop on the edge of a week, and 1 observation over 1 trap night would read as 7 per week. Active days, not trap nights: two cameras at one site for three days are 6 nights and still 3 days. The share is of the whole calendar period, also where the date filter cuts it, so a piece of a week is a gap and not a point from one trap night.
- **A period no site ran long enough is a gap, not a zero.** `mean` is null and the line breaks.
- **On Species rates every site with at least 1 trap night in the date range counts.** The 80% rule over a whole range would empty the table for rotating cameras.
- **Deployments without a site are left out.** There is no unit to put them in. The page shows the `NoSiteBanner`.
- **One site has a mean and no SD or interval.** The lower bound of an interval stops at 0.

**One line or one per species.** `rate-trend` returns `series`, one per line. Without `per_species` that is one series with `label_taxonomy_id` null, the labels in the filter summed. With it, one series per label id in the filter, which must hold 1 to 4 (`MAX_SPECIES_LINES`), in that order. A series is keyed on the label id because the filter is: every observation in scope carries one of the picked ids. Which sites count and their trap nights are the same for every line and are computed once; a picked label nobody saw is a line at zero. On the page this is one control, Lines: Summed, Per species, One chart per species. The label filter turns "every label ticked" into no filter, so with no filter the page takes every label of the project as the lines: a project of two species draws two lines, one of seven asks to pick one to four. The last two are the same request, drawn differently, and a chart each gives a rare species its own scale next to a common one. Lines is remembered per device (`lib/local-settings.ts`). It has its own cell in the control bar. The period size sits under More, next to Site tags, which gives up its cell for Lines on this page. A species line has the species' own colour (`getSpeciesColor`), the same as everywhere in the app; the summed line stays teal ink.

**AddaxAI Connect has the same page with the same statistic** (`services/api/utils/rate_trend.py` and `pages/insights/TrendPage.tsx` there, tests with the same cases and numbers). A change to a rule above goes into both. Two things differ on purpose: effort and events follow each app's own rules, and Connect takes t from scipy where this app reads the table below, so an interval can differ in the second decimal.

**t comes from a table, not scipy.** `backend.spec` excludes scipy from the bundle, and 33 critical values never change. Between two rows the lower row is used, so an interval is never narrower than the exact one.

**Time is cut into periods in one place.** `crud/rate_trend.py` owns days, ISO weeks and calendar months (`period_of`, `build_periods`), the choice between them (`pick_granularity`) and the guard against a corrupt capture year (`MAX_CHART_YEARS`, mirrored in `frontend/src/lib/date-span.ts`, checked before any interval is spread over days). The Explore tab's "Observation trend" card reads its periods from the same module (`get_detection_trend`), but as a **count, not a rate**, and that is a speed decision. Effort per period means reading every file row of the scope: 1.6 s on 480,000 files, and 9.4 s when it ran next to the Explore tiles and the map, which load the same rows. The count is one grouped query, and `test_the_explore_trend_reads_no_file_rows` keeps it that way. Until 2026-11 the card divided every period by the trap nights of the whole scope, which only scaled the counts and changed with the period size; the rate now lives on the Trend page, one click away.

**Two pages, two endpoints, one frame.** Trend (`GET /api/statistics/rate-trend`, `get_rate_trend`) answers "when", Species rates (`species-rates`, `get_species_rates`) answers "which species". They share the loader (`_load_scope`) and each computes only what it shows. Both pages are built on `components/plots/RatePageLayout.tsx`: the page header with its Download CSV button, the banners, the Explore tab's filter bar (`useExploreFilters`, `ExploreFilterBar`, so a link from Explore lands on the same selection), and "About this view". The chart and the table sit in plain boxes without a header of their own, like every Insights page's one chart or table; the page header says what it is. Trend's Lines and period size are `ControlField`s the page hands to that bar (`barExtra`, `moreExtra`). The chart is `components/plots/TrendLineChart.tsx`, shared with the Explore card. Effort per period comes from `nights_per_day` in `crud/trap_nights.py`, which sums to the trap nights every other rate uses.

Download CSV writes what the page shows (`lib/insights-csv.ts`, the rule is in `FRONTEND_CONVENTIONS.md`), in the user's rate unit, with `per_trap_nights` naming that unit and the filters repeated on every row. It is built in the frontend because only the frontend knows the unit. The Export page is not involved.

## Species colours

Every species-coloured surface (Labels grid chips and boxes, Counts chips, video overlays, the map popup, the annotated JPEG export) reads one map, assigned per project by `assign_label_colors` in `backend/app/api/crud/label_colors.py`. The rule:

> Sort the classes present in the project by taxonomy (class, order, family, genus, species, variant, name), then give rank `i` the palette entry `i mod 18`. The palette is ordered farthest-first, so consecutive entries contrast most, and consecutive ranks are the classes most likely to be confused for each other.

A class is whatever names the box: its species when a classifier named one, the detector's category when none did. Which model it came from makes no difference, so "animal", "person", "vehicle" and another detector's "elasmobranch" take palette slots exactly like a species. A category carries no taxonomy, so those sort together in front of the species, by name.

"Present" is `present_label_rows` in `crud/sequence.py` for anything with a taxonomy row, and `present_category_rows` beside it for a category that has none, both the same scope as the label filter, so a class can never be filterable without a colour or the other way round. A category is only ranked when boxes still show it: once every elasmobranch box carries a species, the category is never drawn and spends no slot.

**Why not a hash of the label.** Until 2026-08-27 a label was hashed onto the brand gradient (teal to yellow). Hashing has no idea which other species are on screen, so with ten present species two of them land on the same or a neighbouring colour almost every time (the birthday problem), and the middle of that gradient is all olive, which a beta tester reported as "two shades of green on two rodents". `docs/guides/check-labels.mdx` promises the odd one out stands out by colour; only a scheme that looks at what is present can keep that promise.

**One implementation.** The frontend reads the map from `label_colors` in `GET /api/sequences/filter-options` (`useLabelColors`, mounted in `AppLayout` and `FolderRunLayout`; `colors_for_labels` on the backend, from the labels that request has already found) and `getSpeciesColor` only looks the key up, by `label_taxonomy_id` or lowercased label name. The export gets the same map through `detection_color(label, category, colors)`. There used to be a byte-for-byte Python mirror of the TypeScript hash, pinned by a test; that is exactly the kind of drift a single implementation removes. Do not add a colour algorithm on the frontend.

**Consequences to know.** Colours are per project, and a class that first appears through a relabel shifts the classes after it by one slot, so `invalidateLabelQueries` refetches the filter options, which carry both the map and the label tree, on every relabel. A key the map does not know renders neutral grey on screen (visible, never plausible) and a deterministic palette pick in the export, which can only happen for something that passes the media threshold but not the counting threshold. Class 19 onwards wraps; that pairs a class with one eighteen ranks away, which is almost never a relative.

**Eighteen, not twelve.** The palette grew on 2026-09-11, keeping the original twelve exactly where they were so no project's colours moved. The limit is not the number of colours the eye can tell apart but the palette's own recipe, a narrow chroma band over a few lightness steps, which is what stops it looking like a box of highlighters. Inside that recipe eighteen is free: every added colour is at least 16 CIEDE2000 from everything already there, so the closest pair is the same 16 it was at twelve, and the worst step between neighbouring ranks improved from 16 to 30 because the weak wrap from the last colour back to the first went away. Twenty would cost a little (closest pair 15.1) and rebuilding all of them from scratch scored worse on both counts. The real weak point is colour vision deficiency: two of the original twelve are already indistinguishable under deuteranopia, more colours makes that worse, and the pill's species name is what carries the meaning.

**There is no category table any more.** Until 2026-09-10 the three MegaDetector categories held fixed colours (animal teal, person orange, vehicle light teal) and took no slot, and the palette was generated to avoid those three. That special case existed in three places and they had drifted: `label_colors.py` and the frontend gave any other detector's category the animal teal, while the export's own table gave it the brand red, so every unclassified box of a marine run drew teal on screen and red in the JPEG, in the same red as palette rank 0. One rule for every class removes all three copies. MegaDetector's categories still get a `__builtin__` taxonomy row at ingest (`taxonomy_db.ensure_builtin_labels`), which is now only how they reach the map, not a different colour for them.

Pinned by `tests/api/test_label_colors.py` and `tests/ml/test_visualisation_style.py`.

**How a box looks is one file.** `lib/detection-overlay.ts` holds the stroke, the corner, the label pill's layout, the dim fill and the selection rule: `OTHER_BOX_DIM`, with a box selected the others fade to a quarter, pill included, on the still and in the player alike (until 2026-11-03 the player faded them and the still did not). Not hidden, because the labels of the others are what a person reads to pick the next box. Resize handles belong to the selected box alone, on a photo and on a clip's frame alike (since 2026-11-03; a clip's boxes were fixed before). The renderers stay separate, Konva for the editable still and SVG for the player, the card modal and the tiles, and read those numbers.

## Insights (in-depth analytical views)

The Insights section in the sidebar hosts page-wide, scientifically-grounded visualisations that go deeper than the Dashboard's glanceable summary. Each view is its own route under `/projects/:id/insights/...` with its own filter bar and URL state persistence (via `frontend/src/lib/filter-url.ts`). The parent `insights` path redirects to the first child (`insights/map`) so clicking the parent does something useful. Future views slot in next to the existing ones.

### Map

`/projects/:id/insights/map`: per-deployment observation rate per 100 trap nights plotted on a base map. Three spatial views: trap-night-normalised rate, absolute observation count, and a heat-style density layer.

### Activity overlap

`/projects/:id/insights/activity-overlap`: 1- or 2-species temporal activity comparison modelled on the R `overlap` and `activity` packages. Two `SpeciesPicker` dropdowns drive the chart; with two species selected, the page also renders the Ridout & Linkie 2009 overlap coefficient Δ with a 1000-rep percentile bootstrap CI.

The math lives server-side in `backend/app/ml/activity_analysis.py` so it can be unit-tested in isolation:
- `fit_circular_kde()`: von Mises kernel density on a 240-point grid over [0, 24) hours. Post-normalized numerically rather than computing the closed-form `1/(2π·I₀(κ))`, which avoids a scipy dependency.
- `overlap_coefficient()`: Δ = ∫ min(f_a, f_b) dt over the grid.
- `bootstrap_overlap_ci()`: 1000-rep percentile bootstrap, fixed seed for deterministic results.
- `classify_diel()`: Bennie et al. 2014 ≥ 0.70 density-in-phase rule (diurnal / nocturnal / crepuscular / cathemeral). Falls back to a fixed 06:00-18:00 day window when sun bands are unavailable (polar latitudes, missing tz).

Sun-time mode (Vazquez et al. 2019 double-anchored transform) lives in `backend/app/ml/sun_time.py`:
- `per_date_sun_phases()`: looks up `(dawn, sunrise, sunset, dusk)` per unique observation date via astral, using the project's IANA timezone. Works for DST zones (`Europe/Amsterdam`) and fixed-offset zones (`UTC`, `Etc/GMT-3`) alike. Returns `None` for polar dates that astral refuses.
- `compute_anchors()` / `compute_anchor_bands()`: mean sunrise / sunset (and dawn / dusk) across every non-polar observation date. Both species share the same anchors so the two KDE curves sit in the same frame.
- `transform_to_sun_time()`: piecewise-linear double-anchor mapping: per-day sunrise / sunset stretch or compress to the anchor sunrise / sunset, with daylight and nighttime portions handled separately. Observations on polar dates are dropped and counted separately so the UI can surface the loss.

**Sun bands are ordered, not clamped to the clock.** astral returns each event on the calendar date asked for, so an evening event past midnight comes back as the one from the start of that date: civil dusk above ~59 N in midsummer (Oslo 00:30), and sunset itself where the clock runs far ahead of the sun (Nome, Alaska, mid May). `per_date_sun_phases` unwraps them around that date's sunrise, so every `SunBands` holds `dawn < sunrise < sunset < dusk` within one day and a value may leave [0, 24): dusk arrives as 24.5. The schema refuses anything else. Every consumer tests membership with `in_sun_band` (`sun_time.py`) or its mirror `inSunBand` (`frontend/src/lib/sun-bands.ts`), never with `start <= h < end`; the chart paints each band one day either side and clips. Wrapping a value back with `% 24` is what broke the chart and the diel fractions in issue #126, so do not add one.

The CRUD function `get_activity_overlap()` in `backend/app/api/crud/statistics.py` reuses `_avg_site_location()` and `_compute_sun_bands()` from the existing activity-pattern endpoint, applies the project's `independence_interval` to event grouping (no per-plot override: the interval is shown as read-only metadata next to the chart), and returns one round-trip with both species' KDE densities, the rug-tick samples, the Δ block, the diel classifications, the clock-mode sun bands, the sun-mode anchor bands, and the effective `time_axis` (which silently downgrades to `clock` if the project has no site coordinates or every observation date is polar). Wire format and tz handling follow the conventions in the "Datetime conventions" section below.

References that motivate the design choices: Ridout & Linkie 2009 (J Agric Biol Environ Stat), Meredith & Ridout's `overlap` R package vignette 2014, Rowcliffe et al. 2014 (MEE), Vazquez et al. 2019 (MEE), Lashley et al. 2018 (Sci Rep), Bennie et al. 2014.

### Calibration

`/projects/:id/insights/calibration`: per AI label, the score from which 90, 95 and 99% of its labels are right, fitted on yes / no / can't-tell answers to "Is this a <label>?". Answers live in `calibration_answers` (one row per detection, the AI's label and score copied in at answer time) and never read or write `verified` or `label`, so the sample is not tilted towards the mistakes people verify.

- Sample (`draw_batch` in `backend/app/api/crud/calibration.py`): the Labels grid scope by `original_label`, minus the "nothing here" labels, unanswered only. The score range and a `random()` draw per bin (5 bins, batches of 20) run in SQL, so Python never holds more than 100 rows.
- An answer carries the label it was asked about and is refused (404) when a reprocess has relabelled the detection since.
- Labels under `MIN_POOL` (100) detections are left off the page unless they have answers; the response carries `left_out` and `min_detections` so the page states the rule without a second copy of the number.
- Fit (`backend/app/ml/calibration.py`, numpy only): logistic regression on logit(score) with a small ridge on the slope, band by the delta method on the logit scale. A curve needs 10 right and 10 wrong. A label with fewer than 10 wrong answers shows "155 of 160 right: at least 93% right" instead (`lower_bound`: the exact one-sided 95% binomial bound, which without a wrong answer is the rule of three), because a label that is nearly always right never collects 10 wrong ones. The wording lives in `frontend/src/lib/calibration-summary.ts`. A target above the answered range is "not reached", never extrapolated.

## Resuming an interrupted analysis

An analysis is all-or-nothing per deployment: nothing reaches the database before phase 6. A beta tester lost a 5,073-image folder to a power cut (2026-08-21) and asked for the checkpoints v6 had. The answer covers the model steps, which is where the hours go: photo and video detection, and photo and video classification.

**One method: a results journal per step.** `app/ml/inference/journal.py` is a file with one JSON line per finished item and a first line with the settings the results were made under. Four journals live in `<folder>/.addaxai/projects/<project_id>/`, named in `app/ml/resume.py`:

| Journal | Written by | One line per |
|---|---|---|
| `detection_image.jsonl` | `detection_script.py` | photo |
| `detection_video.jsonl` | `tracking_script.py` | video, after its track crops |
| `classification_image.jsonl` | `classification_worker.py` | photo, once every crop of it has a species |
| `classification_video.jsonl` | `classification_worker.py` | video, with its cover frame number, written after the picture |

**One rule: the settings on the first line must match the current run exactly, else the journal starts over.** The app writes that line (`journal.prepare`, through `_prepare_journal` in the worker) before each step, so the scripts never decide what is valid. They read the journal, skip what is in it and append the rest (`journal.resume`). What a step's results depend on is one function each in `resume.py`: photo detection on the detector, image size and augment; video detection also on the frame rate (the tracker's values follow from the detector and the app's constants); classification on the species model and the detection settings of its boxes, because other boxes are other crops.

**Per file, not per count.** A finished file is found by its name, a crop by its file, frame and box, never by its place in a list. So a folder that gained files since the crash continues and analyses only the new ones, and a line for a file that is gone is left out with the file. Only work that succeeded is written: a photo that could not be read, a crop that failed or a cover frame that could not be decoded is done again on the next run. A file replaced by another with the same name is not noticed.

**A step always runs, there is no "finished" state.** With everything in its journal a step skips every item and writes its result file again. It still loads its model, because the result file needs the model's class names.

**Writing.** The journal is opened once per step and every line is flushed to the operating system as it is written, so a crash of the script or the app keeps it; it is forced to disk every 30 s (`SYNC_SECONDS`) and at the end, so a power cut can cost the last half minute. A crash mid-line leaves half a line: reading stops at the first line that is not whole, and `resume` cuts the file back to there before it appends. A value JSON cannot hold is written as its text, as the megadetector package writes its EXIF (`force_str`), so a photo read from the journal lands in the results file exactly as a new one would. Measured on an M-series Mac: a million lines of photo-sized results take about 5 s to write and 2 s to read back, and counting them for the dialog takes 0.1 s.

**Progress after a resume** starts where the step stopped, and its speed and remaining time count only the work of this run. Photo detection's bar is tqdm with `initial` and `smoothing=0`, whose remaining time is this run's average speed, and the app shows it as it is. Classification measures its speed from its first progress tick (`classification_rate` in `json_pipeline.py`), which carries the crops already done. Counting the earlier run's work as this run's showed 10 s where 33 s were left. MegaDetector's own checkpoint, which this replaced, rewrote the whole results list up to a hundred times per run; that rewrite is what stopped a user's 189k-image run at 1h36 (2026-11-17).

**Photo detection is our script around the package's own work.** `detection_script.py` is the plain path of the megadetector package's `run_detector_batch` (one process, no image queue) with the journal in place of its checkpoint. The work per photo is still the package's: `_process_batch` and `_process_image` load the photo, run the detector, keep the boxes above the threshold and read the size and EXIF tags. Both are private, so the script runs on one version of the package only, `TESTED_MEGADETECTOR`. Three things keep that version in step:

- `tests/ml/test_detection_script.py` fails when an env recipe pins another version. Bumping megadetector means reading `run_detector_batch.main`, `_process_batch` and `_process_image` of the new version again before moving the constant.
- An env whose installed megadetector differs from its recipe's pin reads as not usable for a model (`_megadetector_differs_from_recipe` in `_validate_env`), so the model set-up of a project or a folder run rebuilds it before an analysis. The app still starts on it: the setup check asks only `env_boots`, because an outdated env must not lock review and export, offline included. The scripted setup (`backend --setup`) rebuilds such an env too (`outdated_envs`, through `force_envs`), so a machine an IT department prepares needs no download later. Older versions name their detection categories another way (a class-mapping function and module globals), so the script could not serve them without a version branch.
- The script itself refuses any other installed version at start (`check_version`), with a message that says to set the model up again.

**What restarts on a resume.** Everything after classification: merging, the database load, postprocessing and embeddings. They are cheap next to the model steps.

**Who keeps the journals.**

- Cancel keeps them. The cancel handler never touches the artifacts folder, so cancel is a pause for free; the queue entry goes back to pending and the next Start continues on its own. The cancelled-state text says so.
- App quit keeps them, and `lifespan` calls `kill_all_tracked()` first, because a step lives in its own session (`popen_group`) and would otherwise run on for hours after the backend is gone. The one shape still uncovered is the backend process alone dying hard (`kill -9`, OOM kill) while a step lives on; it then finishes and its journal holds everything.
- "Run again" wipes them, unless the user chose Continue: `POST /api/folder-runs/{id}/rerun` with `keep_checkpoint` makes `reset_folder_run_data` pass `keep_names=KEEP_ON_CONTINUE` (the journals and `video_frames`, where the track crops and cover frames are) to `_delete_deployment_artifacts`, which then removes every other child of the project folder and skips the empty-parent roll-up. Every other caller of that helper keeps today's `rmtree`.
- A finished folder deletes them with the other intermediate files.
- A hard kill in projects mode used to leave the placeholder deployment behind (today's date, no files), which blocked re-adding the folder, and deleting it by hand wiped the work with it. `reconcile_interrupted_jobs` now deletes, for each stuck `processing` entry, the deployments in the same project with the same `folder_path` and no `File` rows, database only. That is exactly the placeholder; the only other zero-file source is `POST /api/deployments`, which nothing in the app calls and which never pairs with a processing entry.

**How the user meets it.** Folder runs: the failed-run dialog asks the lookup (`GET /api/folder-runs/lookup`), which returns `detection_resume` for a `failed` entry: how many files the journals of the run's first model step hold under the *saved* settings (`resume.files_done`), out of the picker's live photo and video counts, each counted only when the media filter lets the run read that kind. The first step is detection, and classification for a model that reads the whole image (`detects_boxes`): counting detection alone never offered Continue for such a model, and its re-run wiped the classified photos. The dialog has one text for every case. It only shows Continue while the form still holds the saved detection settings, and the frame rate when the folder has videos (`canContinue` in `FolderRunModelStep.tsx`), because a re-run persists the form first and the worker would otherwise start over the journal the dialog just promised. Every entry path leads to the same page: a folder that has a run already opens that run's setup step. Creating a run can no longer delete one: `POST /api/folder-runs` on a folder with a run returns that run. Projects mode: retry is re-adding the folder, which lands under the same project id and therefore the same artifacts folder, so the worker continues on its own; its log says "Continuing photo detection: N result(s) from an interrupted run" and the progress bar starts where the step stopped. The worker's own `prepare` at run start is the decision in both modes; the dialog is a preview.

**The failed entry says so.** When an entry fails, the handler asks `resume.files_done` with the settings that run used, and only when something was kept appends `WORK_KEPT` to the raw error: "Work that was already finished is kept: analyse this folder again with the same settings to continue." An entry that a crash or power cut left behind is settled at the next start by `reconcile_interrupted_jobs`, which cannot ask; its text, "Add this folder again to continue: finished work is kept", holds whether or not anything was finished. One constant in `detection_worker.py`, worded to hold in both modes, so the promise is exactly what the next run will honour. The unreachable-folder message ends with the same constant without the check, because a drive that is gone cannot be asked. Why: the 189k-image run of 2026-11-17 showed only `OSError: [Errno 22] Invalid argument`, and projects mode had no other place that says re-adding the folder continues the run.

**Consequences to know.** Queue folder paths are stored through `normalize_folder`, so a typed trailing slash cannot break the ghost rule or the folder-run lookup. A run that crashed before the journals existed (7.28.0 and older) starts over once; its `md_checkpoint.json` stays in the artifacts folder until the folder is run again from scratch or removed. The journals sit on the user's own drive; a project deleted while a ghost's journals remain leaves them behind.

Pinned by `tests/ml/test_journal.py`, `tests/ml/test_detection_script.py`, the journal tests in `tests/ml/test_tracking_script.py` and `tests/ml/test_classification_worker_subprocess.py`, the resume tests in `tests/api/test_folder_runs.py`, `tests/api/test_jobs.py` and `tests/test_detection_worker_isolation.py`, and `tests/test_job_cancellation.py`. User-facing wording: `docs/docs/help/faq.mdx`, "The app says the previous run did not finish".

## Result JSONs are written verified

`write_json_verified` (`app/ml/inference/verified_json.py`) writes the expensive result JSONs to a `.partial` sibling, fsyncs, parses the written file back, and only then renames it over the real name. It retries twice and then raises an OSError naming the path. Five call sites: the detection JSON in `megadetector.py`, the video results in `tracking_script.py`, the classification rewrite and the merge in `json_pipeline.py`, and the species translation in `detection_worker.py` (see "Where a species model's boxes come from"). Small option and temp JSONs keep their plain writes, they are cheap to recreate.

Why: a results file can represent days of GPU work and often lives on an external drive. On 2026-10-01 a user's 45-hour MegaDetector run over 789k images wrote its 350 MB results JSON, the write returned cleanly, and nine seconds later `json.load` failed 16 MB in (7.2.1, Windows, secondary drive). `json.dump` cannot emit invalid JSON and a reported write error raises before the success log line, so bytes that differ from what Python wrote are the storage layer's doing; delayed-write failures on removable drives look exactly like this. Verification costs one extra parse (seconds, even on that file) and catches truncation, disk-full and delayed-write failures while the data still exists in memory and a retry is free. A drive that lies past fsync can still serve the verify read from cache, so this is a seatbelt, not a guarantee.

The reader side is `load_results_json` in `json_pipeline.py`: a results JSON that fails to parse raises a message naming the file and the likely cause (full or failing drive) instead of a raw `JSONDecodeError` character offset, which on 7.2.1 surfaced to the user as "all 1 deployment(s) failed". Pinned by `tests/ml/test_verified_json.py`, including fault injection where the first write lands truncated.

## The cover frame (videos)

After video detection (phase 1), one frame number is selected per video as its cover: the picture on the Files tile, the still beside a copied clip in the folder-run output, and the frame the Files viewer opens on. **Nothing is judged on it.** A video's detections are its tracks (see "Every video is tracked"), each with its own card on its own frame; the cover is the clip's picture and no more. The algorithm:

1. Score each frame by summing **every** detection's confidence (>= 0.3), whatever its category
2. Among confidence ties, prefer the largest union bbox area (within 90% of the best)
3. Blank videos, and videos whose detections are all below 0.3: the middle frame

**The decision reads the JSON only, and happens before anything is decoded.** `scoring.choose_frame_number` takes the detection list plus the frame count and returns a number. Ordering it this way is what keeps memory flat, and it is why there is no sharpness tier.

**How many frames you want decides how you fetch them.** Measured on real camera-trap clips: a seek costs ~85 ms, a sequentially walked frame ~1.6 ms, so **one seek is worth about 55 walked frames**. That single ratio is the whole rule, and it splits the two callers:

| Caller | Frames wanted | How |
|---|---|---|
| `best_frame.py`, and the classifier when a clip has nothing to crop | 1 | `read_frame_by_seek` |
| the classifier with crops (11 to 51 frames) | many, close together | `iter_wanted_frames`, walking |
| any frame a person looks at (`/image?frame=N`, a card cut on request) | 1, any | `services/video_frame_service.py`: an ffmpeg keyframe seek and decode, hardware where there is one, aimed a quarter frame early (half landed one frame early on every AVI, whose clock ticks in whole frames), a 64-entry memory cache, nothing on disk |

Until 2026-08-03 everything walked, and `best_frame.py` carried a comment claiming it decoded "only the frame we are going to keep". That was false: it decoded every frame *up to* the one it kept. Since a video with no confident detection is sent to `total_frames // 2`, and blank is the majority of clips, it decoded **half of every empty video and discarded it**. On a beta tester's 1595-video run that was 85 minutes, 71% of the MegaDetector video detection time itself. This was invisible for two months because the May refactor (bulk frames to disk removed) and the July one (sharpness tier dropped, `wanted` shrank to two frames) both really did fix something, disk and memory respectively, and the comments they left described *retention* in language that reads like *work*.

**Seeking is verified, never trusted.** `read_frame_by_seek` refuses unless it can prove where it landed, and the caller then walks instead. Two gates, and the order matters: the range check (`0 <= n < frame_count`) decides from the container's own count before any backend is involved, so an out-of-range frame is refused without depending on how honestly a backend clamps; the `CAP_PROP_POS_FRAMES` check afterwards is the weaker one, because FFmpeg's seek sets that counter to whatever you asked for, so it mostly only catches a backend that does not implement the property at all. The consequence to hold onto: **a codec that seeks badly loses the speed-up, it never gets the wrong frame.** What neither gate catches is variable frame rate, where a seek targets a timestamp while MegaDetector numbers frames by counting decoded ones. Camera traps are effectively all constant frame rate; `backend/scripts/check_seek_accuracy.py` compares seeked pixels against walked pixels over a folder of real footage and is how a new camera make gets checked before it is trusted.

**This step must never run on the event loop.** It is minutes of work on a large folder and it used to be a plain synchronous call inside `_process_batch_job`, so the backend answered no HTTP request for the whole 85 minutes and the progress websocket could not report the very step blocking it. That is why it read as a hang rather than as a slow step. It is now `asyncio.to_thread` with a `video_frame_selection` progress phase and a per-video cancel check, and the `except Exception` around it re-raises `JobCancelledError` so a cancel is not swallowed as a non-fatal failure. The embedding input build (Phase 8 and Embed now) follows the same rule since 2026-11-02, through `build_embedding_input_owned_session`, and without a per-card file check: one `stat` per card on an ExFAT USB disk with thousands of crops in a folder froze the API for ten minutes while the modal read "Waiting", and the embedder already skips a picture it cannot open.

**The phase reports no compute device, on purpose.** Every other phase announces one because a model is loading somewhere; this one is CPU-bound video decoding sitting between two GPU phases, and a lone "CPU" row reads as a fault rather than as the ordinary fact that decoding is not GPU work. It is also why `send_progress` only carries `compute_device` forward *within* a phase and `useTaskProgress` clears it when a message omits one: both used to latch, so this phase inherited the detector's "GPU" and claimed hardware it never touched.

There was one, Laplacian variance, sitting below the area tier and also deciding blank videos outright. It required the pixels of every candidate frame, so the caller had to decode and hold each one before it could know which single frame it wanted: tens of full-size images in RAM for a 30-second clip. Measured across real deployments the tier never once broke a tie, because summed detection confidence decided every video that had detections at all. Paying that to settle a tiebreak that does not fire is a bad trade. For blank videos the middle frame is as defensible as the sharpest of three arbitrary samples, and beats the first frame, which is often the empty scene that triggered the camera.

**`best_frame_number` and the JPEG on disk must always describe the same frame.** Deciding before decoding means the chosen frame might never arrive, because containers over-report their frame count. When that happens both callers fall back to frame 0 *and move the stamped number with it*. This is also why the seek is verified rather than assumed, and why the tests assert the written JPEG's pixel content and not just its filename: a filename-only assertion passes happily when the frame came from the wrong place. Stamping the frame you wanted while writing the frame you got is the same class of bug as the crop-service one above: the Labels grid would draw one moment's boxes over another moment's picture.

See `backend/app/ml/best_frame.py` and `scoring.choose_frame_number`.

**Score on detection confidence, never on category and never on classification confidence.** Detection confidence is the only signal present in every detector and classifier combination, so one rule covers all of them, including detectors whose categories are not animal/person/vehicle (`fish`, `shark`, `turtle` need no code change). Two dead ends:

- *Scoring only animals* is what the classifier-fused path did until 2026-07-31. It took its candidates from the classification input, which `extract_animal_detections` restricts to category `"1"` above the classification gate. A clip containing only people therefore scored nothing, fell through to the blank-video fallback, and picked a frame with no idea where the person was. Since the Labels grid only shows best-frame detections, such a video could show no cards at all. It also made the chosen frame depend on whether a classifier was configured, because `best_frame.py` always scored every category.
- *Averaging detection and classification confidence* looks like the general rule and is not. It is really two rules, since a classifier-off run has no second number to average, so the same footage would get a different frame depending on a setting unrelated to how the frame looks. Classification confidence also has no fixed scale: SpeciesNet spreads mass over ~2500 classes and returns top-1 around 0.3 to 0.7 where a 20-class model returns 0.9+. Person and vehicle are never classified at all, so they would compete on a different scale within one frame. And a low classification score usually means two similar species, not a bad picture, which is the opposite of what best-frame is asking.

Both code paths (`best_frame.py` for classifier-off runs, `classification_worker._process_video_group` for classifier-on) score the same population through the same `choose_frame_number`, so they pick the same frame for the same video. The worker receives the population as `scoring_detections`, separate from the `items` it classifies. `tests/ml/test_best_frame_scoring.py` pins all of this, including that the two paths agree.

**A consequence worth knowing:** in a clip holding both, a confident person or vehicle can now win the frame over a marginal animal. Animals used to win by construction, because nothing else was scored.

That reads like a cost and the first real example was the opposite. A test clip of a person in camouflage inspecting a camera produced 31 person detections at 0.65 to 0.95 and exactly one animal box at 0.677 on a single frame, which the classifier then labelled "chimpanzee" at 0.29. Scoring animals only made that lone false positive the whole video: best frame 150, observation "chimpanzee". Scoring every category picked frame 420 and reported "person", which is what the video shows.

Weighting one category above the rest does not encode "animals matter more", it encodes "trust one detector output over its others". When the detector is wrong about the category, that is precisely backwards, and it is why re-introducing a category preference is not the safe-looking option it appears to be.

**Changing this needs a re-analysis to take effect.** `best_frame_number` is written once at load time, so existing deployments keep whatever frame the old rule chose. (Ingest does refresh it when a JSON is re-loaded onto an existing `File` row, so the stored frame never disagrees with the detections sitting beside it.)

**The scoring decides only the picture.** `CONFIDENCE_THRESHOLD = 0.3` in `scoring.py` picks the frame with the most confident boxes as the cover; since every video is tracked, `File.observation_type` comes from the tracks and does not move with this floor.

**Storage:** `best_frame_path` points to the frame inside `video_frames/`: `{deployment_folder}/.addaxai/video_frames/{video_name}/frame{N:06d}.jpg`, capped at a 1920 px long edge. The `files` table stores `best_frame_number` (0-based index) and `best_frame_path` (absolute path to the JPEG). Both are `NULL` for images. The track crops sit beside it as `track{key:06d}.jpg` (see below).

**Usage:** the cover is the clip's picture wherever a whole-file picture is wanted: the tile, the folder-run still, a thumbnail. Do not use it to decide what a clip contains; that is what the tracks are for. A frame that is not the cover is decoded on request through `services/video_frame_service.py`.

### A video box is shown on its track's representative frame, and nowhere else

Every video box belongs to a track, and the track has one card: the box on `Track.representative_frame_number`, the frame of its highest-confidence box. That makes one rule non-negotiable:

> a video detection is visible when `Detection.frame_number == Track.representative_frame_number` of its track

Break it and nothing errors. Cutting a card at a bbox from a different moment returns a perfectly valid JPEG of the wrong place. On a clip of a person walking, 31 of 32 grid tiles were pictures of the background they had already left. The bug survived for months because a slow subject hides it completely: successive bboxes overlap, so the crops still contain the animal, just shifted, and they look right. Only a moving subject exposes it. If you are ever unsure whether a surface honours this, test it with a clip of something walking across the frame, never with a browsing deer.

`ml/detection_visibility.py` holds the rule (`on_visible_frame`, `on_visible_frame_of`, `visible_detections`, one parity test), and these carry a hand copy:

| Module | How |
|--------|-----|
| `services/crop_service.py` | `_resolve_source`: the track's crop, else the cover when the card sits on it, else the frame decoded on request; `None` only for a box with no track or no frame. A sibling frame does get a crop, cut from its own decoded frame at its own box, because the opened track shows them (see below) |
| `ml/inference/similarity_script.py` | `_COMMON_JOINS` gates all three grid queries |
| `ml/embedding_utils.py` | `video_pixels_for`: the crop or the cover; a card with neither is skipped (the embedder cannot decode) |
| `api/crud/sequence_observation.py` | `any_representative` admits a species to the counts |
| `frontend/src/lib/track-utils.ts` | `frameBoxes` draws the boxes of the frame on screen |

There is no verified-anywhere exception: a verdict on the card reaches every box of the track through `in_expanded_tracks`, so the card always carries it, and letting verified boxes through on other frames would turn every frame of a verified track into a grid row and an export row. An untracked video box (an unverified off-cover row of a run analysed before tracking became the standard) is visible nowhere, kept only so a reprocess of that run still matches its JSON.

**The other boxes of a track are not junk, and are not deleted.** Their per-frame classifications are exactly what smoothing and taxonomic rollup consume, and they disagree a lot: one raccoon walking through a clip was read as northern raccoon, american badger, american badger, blank, virginia opossum, northern raccoon, blank on seven consecutive frames. The vote turning that into one label is the system working. They draw in `VideoPlayer`, which has the real frames, they count in MaxN under their track's species, and they are in the recognition JSON with their track; the run's JSON on disk keeps every frame's own scores.

**A track's species is its frames' vote, on every frame.** `vote_tracks` (`ml/track_vote.py`) gives every box of a track the confidence-weighted mean of its frames' class scores: `score[class] = sum(p * conf) / sum(conf)` over the boxes that carry `classifications`, which is the frames at or above the classification gate; the weaker frames were never classified, have no say, and take the result like the rest. It runs in memory at both postprocessing entry points (`run_postprocessing_for_deployment` and `reload_raw_classifications_from_json`), after label exclusion, so an excluded class cannot vote on the no-taxonomy path, and before rollup and smoothing, so both see one species per track. The JSON on disk stays raw, so every reprocess recomputes the vote and nothing can drift; `original_label` mirrors the final label like every machine row. Why the vote: the card frame is the detector's most confident box, the clearest view of the animal, but its species guess is no more reliable than any other sharp frame's, and until 2026-10-30 that one guess named the card and, through `any_representative`, decided which species reached the counts. Combining a track's frames beats a single frame in every comparison found (Mei et al. 2021 on longline fishing video, about 86% single-frame against 93% per track; two 2026 camera-trap papers, where mean probability and majority vote beat trained aggregators, one naming the per-frame "label flickering" it removes). Weighted by detection confidence so that the half-visible frames where an animal enters or leaves cannot outvote the clear views. Why every frame: until 2026-11-05 only the card took the vote and the other frames kept their own guess, so a wolf read as a golden jackal on two frames of REC0004 showed a jackal on those frames under a bar and a card that said wolf, and on a busy frame a misread lowered its species' count by one; the reasoning then was that a person opening a track sees the tracker switch animals by the labels, but the pictures in the Frames view show that switch, and a box with one label in the player and another in the Frames view is two truths. CVAT, DIVE (`confidencePairs` on the track, geometry per frame) and SharkTrack (the expert's species propagated to every sighting) give a track one species the same way. A switch is put right by hand: frames a person relabels are `"human"` and postprocessing never touches them, so they keep their species and count as it. MegaDetector's smoother runs after the vote and judges box by box, only the boxes at or above the counting threshold, so on Aggressive it could relabel a track's clear boxes and leave its faint ones; `tracks_follow_their_cards` then gives every box the card's smoothed scores, so smoothing still decides, for the whole animal. Undoing a card verdict (`bulk_revert_to_original`) skips the frames a person labelled, as `bulk_relabel` does. Always on, no setting. Measured before the card vote on 26 clear camera-trap clips (MD1000 Spruce + Deepfaune 1.5, 30 tracks, 555 classified boxes): no card would change, 7 frames disagreed with their track, 4 of those flipped by smoothing. One consequence to know: a box's `label_confidence` is the track's mean score, usually below the sharpest frame's, so rollup rolls a track up to genus where a single frame stayed at species (three frames at 0.70, 0.60, 0.60 give 0.63, under 0.65), which is the track being honestly less certain. Existing projects pick the vote up on their next reprocess; it is not in the settings hash, so nobody is prompted.

### Two shapes of a file

`GET /api/files/{id}` answers in one of two scopes (`FileScope`, `schemas/file.py`), built by one function, `file_payload` in `crud/file.py`. `all` carries every box of every frame: the viewers (`FileDetailModal`, `DetectionDetailModal`, the Counts modal's focused file), the player and the timeline need it. `cards` carries a photo's boxes, or a clip's cover boxes plus one box per track on its representative frame: the Files tiles, the Counts collages, the next-page prefetch (`warm-files.ts`) and the bulk bar's actions (`FilesTab`), which read `frameBoxes` on the cover and `cardBoxes`, nothing more. Both carry `max_at_once`, the file's MaxN per species at the counting threshold, computed in SQL by `max_at_once` (the rule of `calculate_max_n_for_sequence`, per file: count per frame and species, the peak, the first frame on a tie), so the tile chip, the Files viewer's timeline marker and the Counts row say one number from one place. The sequence detail (`GET /api/sequences/{id}`) embeds each file in the `cards` scope and the Counts modal fetches the focused file in full, the way the Files viewer does. On the frontend `fileQueryOptions(id, scope)` (`api/files.ts`) is the only spelling of the two cache keys, `["file", id]` and `["file", id, "cards"]`; both sit under the prefix the invalidations target. Until 2026-11-02 there was one shape: a BRUV clip of 59,154 boxes was 28 MB of JSON, every tile fetched it, seven at once on a page of the CFD project, the sequence detail embedded it for every file, and even the thumbnail picture request loaded every box to read a path; the Counts modal waited 15 s on it. In `cards` the same clip is about 2,300 boxes and 1 MB, and the picture and video endpoints read the row alone (`get_file`).

## The similarity order

`_greedy_walk` in `ml/inference/similarity_script.py` puts crops in a look-alike order: start at the densest crop, then always step to the most similar crop not yet placed. Sort by similarity walks its crops with it, and sort by sequence walks one representative crop per sequence.

**The neighbours are looked up in batches, then walked.** The walk used to run one FAISS search per step. Every crop's 64 nearest neighbours (`WALK_NEIGHBORS`) are now looked up first, in chunks (`_nearest_neighbors`), and a step reads that table. About 1 step in 15 finds all 64 already placed, and then compares the crop with every other one. The order is exactly what one search per step gave; `tests/ml/test_similarity_order.py` holds it to that against the old walk, kept there as a reference. It is faster because a batch of queries is one matrix product and a single query is not.

**One lookup, two readers.** The similarity sort also shows, per crop, how many of its ten nearest look-alikes share its label (`_compute_neighbor_signals`, the vote behind the meter and the suggestions). The vote reads the first eleven columns of the table the walk was given, so the similarity sort searches once. It used to search a second time for the vote, 5.5 s at 48,103 crops. The suggestions sort and the badge do not walk, and look up only the eleven the vote needs. The first columns of a 64-wide search are those of an 11-wide one, except between exact duplicates, where which twin is listed was arbitrary before too.

Measured on Caltech Camera Traps (CCT-20): 48,103 crops with true species, DINOv2 ViT-L, 1,024 dimensions, on an M-series Mac (2026-12-12). Not measured on Windows or Linux.

| Crops | One search per step | Batched | Same order |
|---|---|---|---|
| 2,000 | 0.4 s | under 0.1 s | yes |
| 7,000 | 4.9 s | 0.4 s | yes |
| 20,000 | 44 s | 6.1 s | yes |
| 48,103 | 239 s | 37 s | not compared |

The cost still grows with the square of the number of crops, and the steps that run out of neighbours are most of what is left (28 of the 37 s).

**`MAX_EMBEDDINGS` is 50,000**, up from 20,000: about the wait 20,000 used to cost, and the number of cards the sequence sort already sends to the grid (`MAX_DETECTIONS`). The grid was tested with 48,103 cards: it scrolls freely, and the page's memory peaked around 300 MB while the answer was read and settled under 100 MB.

**Tried and dropped: grouping first.** Splitting the crops into `sqrt(n)` groups with k-means, ordering the groups and walking each one orders 48,103 crops in 2.3 s. It was built and taken out again, for two reasons. The order is a little worse: the next card is the same species 90.3% of the time against 91.6%. And it is not stable: when three crops leave the pool and the sort runs again, 37 to 48% of neighbours are still neighbours and a typical card moves thousands of places, where the walk keeps 86 to 100% and moves nothing. The sort runs again after a relabel from the detail window, on leaving a focused view and on a reload, so the grid changed under the person checking it. A fixed starting point for the grouping did not help.

**No order keeps species together.** A crop's nearest look-alike is the same species about 94% of the time, which is the ceiling for "next card same species"; the walk reaches 91 to 93%. A full hierarchical tree over all crops scored the same and took 31 s at 7,000. The nearest look-alike is also from the same camera location about 80% of the time: the embedding groups by background as well as by animal. In any order, most of a crop's 50 nearest look-alikes sit more than 50 cards away (63 to 81% of them with the walk). That is why sort by cluster was dropped and why find similar exists.

## Every video is tracked

Every video goes through `ml/inference/tracking_script.py`: the detector on every sampled frame (`Project.video_fps`, default 3 since 2026-09-14: the benchmark's peak with the post-filter on, and SharkTrack's own rate; it was 2), BoT-SORT linking the boxes into tracks, one `tracks` row per animal, person or vehicle followed, `track_id` on every box. There is no switch. The Labels page reviews one card per track; the Counts page counts MaxN across every frame; the Files viewer shows a clip as its cover with its tracks as bars. The design, the decisions and the comparison with other platforms are in `MARINE_VIDEOS_DESIGN.md` and the plan of 2026-09-08.

**One rule.** The visibility rule above: a box is visible on its track's representative frame. A track's representative frame is the frame of its highest-confidence box (SharkTrack's choice; ties to the earliest frame), decided by `summarise_tracks` in `scoring.py` from the rounded confidences in the JSON, pixel-free like `choose_frame_number`. The tracking script keeps the crop of that same box while it decodes, comparing the same rounded numbers, so the crop and the card never disagree. `on_representative_frame()` is a correlated EXISTS, so it drops into every query without a new join.

**Every video box has a track.** The detections the tracker followed; a full-image classifier's synthesised boxes (`synthesize_full_image_video_json` puts them on one track, so the clip is one card); and the boxes of videos analysed before this change (migration `f769a2f4166a` gave every box that was visible under the old rule, on the best frame or verified, its own one-frame track); and the boxes a person draws on a clip (next paragraph). A track made this way has no crop; its card is cut from the cover when it sits on it and from a decoded frame otherwise.

**A box drawn on a clip is a one-frame track.** A clip's still in the Files viewer is a canvas like a photo (`canDraw` reads "not while the clip plays"), every box on it can be moved and resized, and the Files viewer is the only editing surface, since the Counts modal mounts the canvas read-only. `POST /api/detections` on a video needs `frame_number` (a 400 without one) and `create_human_detection` gives the box a track of its own (`_track_for_drawn_box`): start, end and representative frame all that frame, one frame, confidence 1.0, no crop. So the box is a card on the frame it was drawn on, and every reader of tracks and cards (MaxN per file and per sequence, the tile chips, the timeline, the sign-off, the exports) sees it without a rule of its own. The key counts down from -1 per clip: the tracker numbers its tracks 1, 2, 3, and `_link_tracks` takes over any existing row whose key is in the JSON, so a hand track keyed max+1 (the September 2026 version, and still the legacy migration's scheme for the rows it made) was one re-run with more tracks away from being hijacked. The negative key shows as-is in the CSV, the Camtrap DP `individualID` and the recognition JSON, honest for a track no tracker made. No interpolation or tracking of hand boxes: three frames means drawing three times, and the guide says to draw on the frame you count on. Drawing on clips was off from 2026-09-09 to 2026-11-03 on the argument that a box on one frame in ten thousand is no way to record a missed animal; MaxN is a per-frame count, so the frame on screen is exactly where the animal belongs, which is what BRUV analysts do on the MaxN frame in EventMeasure. Moving a track's card drops the track's stored crop (`update_detection`), so the card is cut from the frame at the new box on request, a drawn box's own path; the crop file stays on disk unreferenced. A hand box off the cover gets no embedding (the embedder cannot decode video), so Suggestions never show it. `delete_detection` drops a track its last box leaves empty, for a direct API delete; the app marks a wrong box false instead, and a false one-frame track sits on the timeline's rejected row like any other.

**A verdict waits for its frame.** While the next picture loads the canvas keeps the old one dimmed and blurred, without its boxes and without pointer events, and tells its host (`onLoadingChange`); the Files viewer's `canJudge` holds `verify` and `applyLabel`, the two doors every verdict goes through, and disables their buttons until the file and its frame are on screen. It is the file query and `frameReady`, which resets on every file; playback has no frame to wait for and is not gated. Navigation keys stay live. Before this a box could be drawn on the old pixels and saved with the new frame's number, and Enter could judge boxes nobody had seen yet, or sign off a clip still loading as empty (2026-11-05). Every warm-up loads its picture through `canvasImage` (`lib/clip-frames.ts`): the browser keeps a CORS and a plain request of one URL as separate cache entries, so a plain `Image()` warmed nothing the canvas could use.

**Opening a track.** The Frames chip on a video card in the Detections grid (or T) swaps the grid for the frames the tracker followed the animal through, and a verdict there acts on what is selected rather than on the animal. That is what puts a merged track right: relabel the half that followed a different animal and every count is correct, because MaxN reads what is in each frame and not what the tracker believed. Split is still unbuilt and this is why it is not urgent.

Three things make it work. `DetectionSummary` carries `track_id` and `track_frames` (`similarity_script.py`: the SELECT list, `_row_to_meta` **and** `_build_summary`, all three, which is the step that file has skipped before). `GET /api/tracks/{id}/detections` returns every box of the track, in frame order, down to the 0.01 storage floor and whatever its verdict. **A track is one thing on every surface.** The counting threshold decides whether a track is on show at all, through its card (`trackCards` in `lib/track-utils.ts`: the card is `inScope`, the frontend copy of `threshold_or_verified`, the same rule as a photo's box), and that one decision drives the bar on the timeline (`ClipTimeline`), the boxes in the player (`buildOverlayIndex`), the tile chips and the sign-off (`cardBoxes`). Inside a track on show nothing is hidden: the bar spans its first to its last box, the player draws each of them (`isDrawableBox`: only a rejected frame or a box without geometry stays off), the opened track shows each as a card. A rejected track above the threshold stays on show as a hollow bar and draws no boxes, as a rejected photo box keeps its card and loses its outline. History, three rules in a week: the opened track was gated at the grid's slider scope until 2026-10-25 (a 32-frame chip opened to 22 cards), then every box down to 0.01, then from 2026-10-30 morning at the run's classification gate (`classification_gate_used`) because that put 2% boxes on bushes in front of people (10% of the boxes in tracks on the marine test data). That same day the gate was dropped again, because it was a third cut: the player drew boxes at the counting threshold, the opened track at the gate and the bar at the floor, so the bar claimed an animal on frames the player showed no box for and the boxes blinked in and out along a solid bar. The weak boxes are the tracker's claim (BoT-SORT's second association, a box overlapping the predicted one by IoU 0.5 or more, down to the floor), the bar already shows that claim, and hiding the frames behind it in some views made the bars look wrong instead of making the tracker look wrong. If drifted tails or bushes in a track bother anyone, the fix is in `tracking_script.py`, not in another display filter. The chip on the card says "Frames" without a number; the tracker's `frame_count` matches what opens again, so a number would be true, it is simply not needed to decide to open it. And `crop_service._resolve_source` grows a rung for a sibling frame. That rung must never reach `video_pixels_for`, which returns the track's stored crop whenever there is one, so every frame of the animal would render one picture that looks entirely plausible and is wrong.

**The badge and the opened track agree.** The chip counts frames tracked, and opening the track shows all of them, so the two numbers match by construction.

**Three focused views, one rule.** An opened track, the suggestions review and find similar are each a piece of work stepped into from the grid, and each shows only `FocusedViewBar` (Back, one line of context, a rule) above their cards: the filter card, the toolbar and the two notices above the grid are hidden, because none of their controls apply and their counts describe the grid behind. The context names the view: "Frames the AI followed" plus the clip name, or "Suggestions left: N" (which stays true at 0). Not "one animal", because whether it was one animal is what the frames view checks. Back names where it goes ("Back to suggestions" for frames opened from a suggestion), and Esc steps out one level at a time: the selection, then the frames, then the review. **Scope goes in, selection stays out.** The filters are two kinds. *Scope* is where someone works: sites and dates, facts about where and when a photo was taken, which cut evenly through all labels. *Selection* is what they look at: label, verification, both confidence ranges, flagged, liked. A focused view brings its own selection (the review: unverified crops whose look-alikes disagree; a track: every box of one animal), so it replaces the user's, and it never changes the scope. The scope is the pool: the voters, the 100,000-embedding cap and the pill count are all computed inside it. The rule lives in one place per side, `LabelFilters.scope_only` (`schemas/label.py`) and `lib/label-scope.ts`. `_build_sort_params` applies it to the suggestions sort whatever the client sends, and `_build_cohort_params` builds the pill's filters from the same function, so the pill (`do_cohorts`) and the review select the same pool and their numbers agree. The look-alikes in the detail window take the same scope, so they are the crops that voted. Because the filter bar is hidden in the review, its bar names the scope in words (`scopeText`), also when it is everything: "Suggestions left: 8, in all sites, all dates". A track is one clip at one site, so the scope changes nothing there and its bar does not name it. Why the selection stays out: a suggestion is a vote of each crop's ten nearest look-alikes, so a selection filter removes voters by the very thing they vote on. With every filter applied (until 2026-10-29) the user's own verified crops never voted at the default Verified filter, "Verified" emptied the review into a false "All suggestions reviewed", and a label filter left nothing to disagree with. With none applied (until 2026-11-18) a team could not review one site each, and past the cap nothing but the newest 100,000 could ever be checked. The cost of scoping: a small site has fewer voters, so it gets fewer and sometimes other suggestions than the whole project would give it, and a group under 8 crops is dropped. Not done: the similarity sort still votes inside the grid's whole filter set, selection included (`neighbor_agreement` and the A key), the same flaw at a smaller scale; fixing it needs a second, larger load per sort.

**Find similar is the third focused view.** A right-click on a card, or the button in the detail window, swaps the grid for the crops that look most like that one (`lib/find-similar.ts`, `do_search` in `similarity_script.py`). Its selection is: unverified, inside the scope, ranked by similarity. The example is its own nearest look-alike, so it is the first card until it gets its verdict; the picture in the bar is the reference and stays. It starts from the main grid only and its cards carry no track badge, so it never nests with a track (`ownList` in `LabelsTab.tsx` is "the grid shows a list of its own", for both). **The slider is a count down the ranked list, not a similarity score.** Scores cannot be compared between examples: a stump gives thousands of near-identical matches, a moving animal a wide spread, so no threshold fits both, and the user finds the point where the matches turn wrong by looking. **One search loads 1,000, the slider shows at most 500.** A search is a Python process that reads the pool, seconds on a large project, so the slider only cuts the loaded list and a verdict only takes cards out of it. A new search runs when the open cards can no longer fill the slider's count and the last one came back full (`similarNeedsRefill`), and a verdict given while a search runs restarts it, because that search read the database before the write. **The pool is the newest 100,000 embedded crops in scope** (`MAX_SUGGESTION_EMBEDDINGS`: one search, no walk), for every search, the ten look-alikes in the detail window included, so the two always agree. When the cap bites the view says so, from `total_matching > total_loaded` as the sort does. Not done: no "this camera only" switch, because what a camera is depends on how the project was set up (a folder run is one deployment) and the same stump at the same camera ranks on top anyway; a site filter before stepping in does the rest. Sort by cluster was looked at and dropped (2026-12-10): the same order with group borders, and a border invites a bulk verdict on a group whose wrong members are the ones that look right.

**A card verdict carries its label.** Confirming an animal applies that species to every box of its track, not only `verified`. Until 2026-09-11 verify set the flag and left each box's own label, so a red deer card whose track held two frames the classifier read as roe deer stored those two as human-verified roe deer; verified rows are skipped by smoothing and rollup, so the misread was frozen there, and it reached the recognition JSON and the MaxN gate as a real sighting. `apply_card_labels` in `crud/detection.py` is the one implementation, called by verify, bulk verify and the file sign-off. **It carries the label, not the flag.** Siblings get the label with `classification_method = "track"` and stay unverified: `verified` means a person saw that box, which a training set drawn from verified rows will rely on, and the scope rule keeps an inherited weak box out of the counts on its own because it is unverified. Postprocessing treats a `"track"` row as a person's decision (`is_human_decided` in `label_exclusion.py`), or a reprocess would re-fragment the animal's species. Until 2026-10-25 the flag cascaded too, so 31 of a 32-frame track read as human-verified crops nobody had looked at. **It skips a box whose `classification_method` is `"human"`**: opening a track and relabelling three frames is how a merged track is put right, so a later verdict on the card fills in the frames nobody touched and leaves the ones they did. A sign-off carries the labels the same way and flags only the cards. The flag lands on the boxes named plus the card of each of their tracks (`verdict_targets`), so V on frame 30 in the Files viewer still marks the animal's card, which is what the grid and the progress bar read. `original_label` is untouched, so revert-to-original still hands the machine's per-frame labels back. Unverify clears the flag and releases the inherited labels (`release_inherited_labels` sets `"track"` back to no method), so a reprocess may relabel those frames again; unverifying frames inside an opened track releases nothing.

MaxN's video gate follows from that: a species counts when it has a card **or** when a person put that label on a frame themselves. The second half is what makes opening a track work at all, since the card keeps the old species and the relabelled frames otherwise lived in the database and in no count. It cannot admit classifier noise, because a card verdict normalises the track before anything is verified.

**The cascade opt-out.** `expand_tracks` on bulk-verify and bulk-relabel, default true. Only the opened track sends false. It is a parameter rather than a narrower `in_expanded_tracks` because that function does *not* only receive cards: `FileDetailModal` and `SequenceDetailModal` both send the box on the frame currently on screen (`frameBoxes` resolves to the shown frame, and Tab and a canvas click select it), so narrowing the rule globally would stop a Files-viewer Enter from signing off the animal. Defaulting to true also means a caller that forgets it cascades rather than under-applies, which is the safer direction. `tests/api/test_track_cascade.py` pins both halves.

**A track's frames are decoded in chunks.** Opening a track asks for a screenful of frames at once, and every frame that is not the card is decoded from the clip. Until 2026-11-02 that was one ffmpeg seek per frame, four at a time (`MAX_CONCURRENT_DECODES`): on an external drive that chokes on concurrent random reads each seek took minutes, the browser's six connections to the backend were all held by decodes, and every other request, the next track's frame list included, queued behind them, so the grid sat on the empty state's "all verified" text for minutes. Now `warm_track_frames` (`services/video_frame_service.py`) decodes up to `TRACK_CHUNK = 64` of a track's frames with one seek, a select filter picking the sampled frames by offset from the seek and passthrough timing so none is duplicated or dropped; the test builds a clip with the app's ffmpeg and checks the bytes equal the single decode's. The track detections endpoint warms the first chunk before it answers, so the first screen's pictures are in the cache when the cards ask and the wait happens once, in the loading state, which says so and after five seconds names the drive as the usual cause; the crop endpoint warms the chunk from the missed frame on for the rest. One decode per clip at a time for chunks (`_clip_lock`), and one decode per frame at a time for single frames (`_frame_lock`, since 2026-11-03), so a second request for the same chunk or frame waits for the first and then reads the cache: the viewer's prefetch of the next animal's frame and the canvas asking for that same frame a moment later used to run two ffmpeg processes side by side on the slow drive, both past the timeout, both 404, and the canvas then called the clip missing. Per frame and not per clip for single frames, because for an hour that afternoon they took the clip lock and a frame a person asked for waited behind the prefetch of another, up to the timeout on a slow drive (measured 80 s); different frames of one clip run alongside, bounded by `MAX_CONCURRENT_DECODES`. A failed frame on the canvas now says it could not be read, names no cause, and offers "Try again", because a second click on the same bar changes nothing and so asks for nothing. `FRAME_CACHE_SIZE = 256` holds four chunks, more than the grid has in flight. The four-decode bound and the sync endpoints in Starlette's threadpool are unchanged; a decode still holds one of the pool's database connections, which is the next thing to release if a run stalls.

**What is on disk.** Per clip: the cover frame and one crop per track, `track{key:06d}.jpg` beside it, at most 512 px, cut by the tracking script from the decoded frame (1920 px long edge, the cover's own cap) with the crop service's geometry (`ml/inference/crop_box.py`, shared, no `app.*` imports). Nothing per frame. `Track.crop_path` is set by the ingest only when the file is there; a hand track has none, and a track whose card was moved drops its reference. Any other frame is decoded on request (`services/video_frame_service.py`, `GET /files/{id}/image?frame=N`). A reef clip with 300 tracks costs about 10 MB, not 120.

**The track holds no label and no verdict.** `tracks` is one row per animal (`file_id`, `track_key` from the JSON or counting down from -1 for a drawn box, frame span, count, max confidence, representative frame, `crop_path`); `Detection.track_id` points at it, `ON DELETE SET NULL`. The label is the label of the boxes and the verdict is `verified` on them, one home for each fact, so every per-frame query (MaxN, exports, the video overlay) keeps working. A verdict on the card reaches the animal: `in_expanded_tracks` in `crud/detection.py` turns the ids of a request into a criterion matching every box sharing a track, and relabel, X, dismiss and undo go through it; verify and the file sign-off write the flag to the ids named and their cards and let `apply_card_labels` carry the label. A criterion rather than a list of ids on purpose: one card of an 81-minute clip expands to every box of its track and a sign-off to 12,731 of them, while SQLite's default ceiling is 32,766 bind parameters, so materialising the expansion put a long enough drop one clip away from failing the whole verdict with "too many SQL variables". The bookkeeping that follows (`recompute_file_verified_for_detections`, the observation-type refresh, `_recalculate_max_n`) is handed the request's own ids instead, which is enough because every sibling sits in the card's own file. No foreign key to a representative detection, so there is no cycle between the two tables. The purge deletes `tracks` after `detections` and before `files`; a deployment split and a relink rewrite `crop_path` beside `best_frame_path`.

**A tile's number is MaxN, not its tracks.** The Files tile's species chip reads `maxAtOnce` (`lib/track-utils.ts`): the most boxes of that species in any one frame at the counting threshold, the same rule as `calculate_max_n_for_sequence`, so a tile and its count row say one number. Until 2026-11-02 a clip's chip counted its tracks, which is an upper bound inflated by every break in tracking: a fish that leaves and comes back is a new track, and on a BRUV clip the bait bag alone made thousands (HGA_022: 5,154 tracks, 33 fish at once). MaxN is the BRUV convention for exactly that reason, and the per-frame maximum is the standard lower bound for camera trap sequences too, so one rule serves both. The chip's species still come from `cardBoxes`, so a species with no card never gets a chip, as it never gets a count row.

**Seeing a track.** The card modal draws the animal's path on its frame (`trackPath` in `lib/track-utils.ts`) and, under the frame line, where in the clip it was (`TrackSpan`: a bar over `File.duration_seconds`, which the ingest stores from the last processed frame at the frame rate; text only for a file analysed before that was stored). "Open in files view" hands the track along as `lbl_track`. The timeline is `ClipTimeline` (`TrackTimeline.tsx`), mounted by `VideoPlayer` in video mode and by both modals in frame mode: one group per species and, inside a group, as many rows as its animals need to sit beside each other (`packTrackRows` in `lib/track-utils.ts`, one bar per animal in the species colour, faint at `UNVERIFIED_OPACITY` while the card is unverified and solid once it is; a rejected animal has no bar, as a rejected box on a photo has no outline, because until 2026-11-05 its grey "False detection" row selected a box the still does not draw; changing one's mind is Cmd+Z or the Detections grid filtered on the false detection label), the species named on the group's first row with a MaxN button beside it, a playhead, and MaxN markers: the Counts modal builds them from the sequence's rows, the Files viewer from the file itself (`fileMaxNMarkers`, the first frame that reached `maxAtOnce`), both keyed by `speciesKey`, which is also the group key, so one function decides whether a marker finds its row. A bar has a hole wherever the detector missed a sample of the animal (`trackGaps`, holes in frames on the row; `barBackground` draws them as a two-pixel line of the bar's colour through its middle, a second layer of the one element's background, cut to the zoom window, so the lane's five thousand bars gain no nodes; a line rather than nothing because two tracks packed on one row look the same as one track with a hole, and a line rather than a faint stretch because fading is the channel that means unverified, and a faded gap in a verified bar and an unverified bar were told apart only by guessing): the tracker carries a track through up to two seconds without a box, which on HGA_022 is 14,178 missed samples in 5,154 tracks, a sixth of all bar length, and until 2026-11-03 the bar ran solid across them and was the one surface claiming the animal was there (forty bars under the playhead on a frame that drew 33 boxes). On the bar a box is drawn half a step either side of its frame, so the playhead on a sampled frame sits in the middle of colour or in the middle of a hole, never on an edge (the player's rule, a step from the frame on, put the first missed sample's edge exactly under the playhead); the step is measured once per file by `samplingStep`, which the overlay index reads too. Until 2026-11-02 the bars were hatched while unverified and hollow when rejected: at one pixel wide, the width of the median track on a drop, hatching reads as a barcode and hollow says what the row already says. The lane's height is dragged (`useResizableHeight`, the hook the Counts filmstrip divider moved onto the same day), one height per page under `addaxai:timelineHeight:<surface>`, six rows until someone drags: a height that fits the letterboxed Files viewer squeezes the Counts modal's frame grid and filmstrip, so the two are not shared. With no track selected, the bars of the animals that have a box on the frame shown carry a thin outline, the set the frame verify counts, computed from the bar's own runs and gaps against the playhead frame so no new data crosses into the timeline. The verdict shading is the Labels viewer's alone (`TimelineSurface`): the Counts page has no verdict buttons, and faint bars there only wash the chart out. Rows past the height scroll, and selecting an animal scrolls its row into view. The label column is `LABEL_COLUMN_REM`, named once for the rows and the playhead's offset. A bar click selects the track's card and shows its frame through `?frame=`; the ruler above the rows (`TimeRuler`, sticky inside the scrolling lane so it shares the lane's width, with hover state of its own so the mouse does not re-render the bars) names the time and frame under the cursor and a click shows it; the lane shows any frame; P hands the frame on screen to the player, and P again hands the paused frame back (`pauseFnRef`), so the still a person verifies is the moment they watched. Every moment a person picks snaps to the nearest sampled frame (`nearestSampledFrame`, from `fileSamplingStep`): the bars make claims only about samples and the still draws boxes by exact frame, so an unsnapped moment put a bar under the playhead with no box on screen. Until the ruler (2026-11-03) the snap went to the nearest box of an animal live at the moment, which on an empty stretch jumped minutes to the nearest animal. `cardBoxes` in `lib/track-utils.ts` is what "every detection in the file" means on the Files tab: the tile chips, the viewer's actions with nothing selected, the bulk bar and the Counts modal's landing file read it. **The timeline's look and its activity graph.** The lane sits on the app's light surface under the dark picture, because the species palette is made for light backgrounds and dark species at 40% were near invisible on black; an unchecked bar is its colour mixed to half strength (`color-mix`, so the gap line fades with it), not an outline, which would bridge the gaps. The ruler doubles as a graph of the most boxes at once per slice of the window (`frameBoxCounts` and `activityPeaks` in `lib/track-utils.ts`), counted by `drawsInClip`, the player's rule, and scaled to the clip's busiest frame: a peak is MaxN's measure, so it agrees with the markers, and a one-frame spike is not averaged away. A sample holds its count until the next sample, as a bar does, so zoomed in the graph does not fall to zero between samples. The graph is drawn only on a clip whose busiest frame holds more than four animals of any species (`MIN_ACTIVITY_PEAK`): up to four the rows show the count at a glance, and one moose became a slab the length of its own bar. A step rather than a smoothed curve, so its top stays the whole-animal MaxN. The idea is DIVE's detection count timeline and YouTube's most replayed graph, drawn on the strip a person already clicks. With an animal selected the graph counts that species only (`frameBoxCounts`' `species`, the same `speciesKey` the rows and MaxN markers use), because MaxN is per species and a rare species vanishes in a total; not a stacked graph, since the peak of all species together is not the sum of their peaks. The resize handle is always there: a drag up stops where every row shows, a drag down at the ruler and two rows, so the picture can be made larger too. Every clip of known length gets the timeline, rows or none (`ClipTimeline` decides, `TrackTimeline` only refuses a clip of no length): the ruler is how a person moves through and zooms a clip, which a clip whose animals were all rejected, or that the AI found nothing in, needs to draw a missed animal.

**Packing, and why the timeline zooms.** A species used to be one row with every one of its tracks drawn inside it. That is fine for three deer and useless for a shark drop: the bars sat on top of each other and a click landed on whichever painted last. Two tracks only need separate rows when they overlap in time, so `packTrackRows` puts each one in the first row whose last track ends before it starts, else in a new row. Walking them in start order (which `trackRows` already sorts for) makes that greedy pass land on the fewest rows there can be, the most animals of that species ever on screen at once: 702 sharks over 81 minutes need seven rows.

Packing only fixes the vertical collision. Measured on `MMTF_005_manysharks.MP4`, the median track is 0.97 px wide on an 880 px lane, the longest in the whole clip is 5.6 px, and the busiest 90 seconds is 16 px of lane holding 39 animals, so no minimum bar width can make a long clip clickable (39 bars at 6 px is 234 px of bar in 16 px of lane). Hence the zoom slider: each step halves the visible span and the window stays centred on the playhead, clamped at the clip's ends. The playhead is therefore the scroll position, so clicking in the lane pans and playback scrolls the window along, and there is no second piece of state to keep in step with it. A sideways swipe or a shift-scroll over the lane pans the same way, by moving the playhead: the timeline previews the moved playhead itself and hands it to the player through `onSeek` once, `PAN_COMMIT_MS` after the last wheel tick, because in frame mode a seek decodes a frame from the clip and one swipe is dozens of ticks. The listener is native and non-passive, since React's `onWheel` is passive and a sideways swipe left to the browser is its back gesture. The slider is not rendered at all when the clip is too short to zoom into. Bars outside the window are not rendered, so zooming in costs less than the overview does.

**The video overlay has one source of truth.** `frontend/src/lib/video-overlay.ts` answers what the overlay shows at a moment: which boxes, where they are between the frames the detector sampled, the dimming of unselected tracks, and the trail behind each animal. `VideoPlayer` holds two renderers over that one answer, SVG for the screen and canvas for the annotated MP4 it records, and neither decides anything. They used to decide separately: the recorder carried its own copy of the frame lookup and the fade, and had already drifted, never dimming the other tracks. If you change what appears on a playing video, change the module.

**Boxes move between samples; nothing is invented across a gap.** One rule covers every case: a sampled box is drawn for one sampling step starting at its own frame, gliding to the next sample when that sample is one step away and holding its position when it is not. So an animal never glides through a stretch the detector could not see, nothing is drawn before a track's first sample or more than one step past its last, and a track ends by stopping. The old hold-and-fade (`HOLD_FRAMES`, `FADE_FRAMES`) is gone with the boxes-vanish-between-samples problem it covered for; it drew the previous sample at the previous sample's position for about a second, which on a fast animal was simply the wrong place.

The sampling step is measured from the file's own frame numbers, the smallest positive gap between samples, not taken from `Project.video_fps`: a clip analysed before that setting last changed keeps its own older spacing, and the file's numbers cannot disagree with the file. A track's own boxes are a subset of the sampled frames, since detection fails on some, which is why the gap clause exists at all. `FRAME_EPSILON` covers the float error in `currentTime * frameRate`, without which seeking to a sample that follows a gap landed a hair short of it and drew nothing.

**An interpolated box is a position the detector never reported.** It is display only: never stored, never counted, never in a data export. It does appear in the recorded MP4, because that file is meant to match what you reviewed, so that video is the one artefact where a drawn box is not a detection.

**A stored box is the detector's own box; the tracker only says which animal it is.** BoT-SORT's output row holds its Kalman estimate (`STrack.result` reads `self.mean[:4]`), not the detection it matched, and until 2026-11-05 that row was stored. It trails a moving animal: paired with its own detection on two minutes of HGA_022 (CFD) the median IoU was 0.80, a third under 0.7, the centre 7% of the box size off (23% for one box in ten); 0.95 on camera trap clips. So the still, the card crop, the box the classifier cuts and MaxN's boxes showed where the filter thought the fish was, while a photo showed the detector's box. Now every stored row is the detection the track matched on that frame. Since 2026-11-09 the tracker is our own (`botsort.py`, below), and each track carries the row index of the detection it holds, so `BoTSORT.update` returns that detection's box, score and class directly. Before that the script had to find the detection from ultralytics' per-score-group `idx`, behind a guard that stopped the run if ultralytics ever numbered differently; both are gone with the swap. Re-matching by IoU, as Roboflow's supervision does at 0.5, would drop the boxes the tracker accepted at SharkTrack's `MATCH_THRESH` of 0.97, down to about 0.03 IoU, which are exactly the fast animals.

**A track starts on the detection that started it.** ultralytics reports a track from its second matched frame (at once only on the first frame of a video), so its first detection never reached the JSON and a bar started one sample late. `BoTSORT.update` returns the tracks born on the frame, still unconfirmed, beside the confirmed ones; the loop keeps them one frame and stores the box when the track is reported, and a track that is never confirmed is dropped as before. The false-positive filter judges the track as stored, so the birth frame counts towards its second of life and its motion. Measured on the same HGA_022 cut: all 3,622 earlier boxes kept their track and frame, 145 birth boxes and 5 short tracks (26 boxes) were added, MaxN rose from 31 to 33 through the birth boxes; on five camera trap clips one box was added. Every stored box was then exactly one of its frame's detections (3,793 of 3,793). Projects analysed before this keep the Kalman boxes until they are analysed again.

The overlay therefore runs off fractional time while the timeline still runs off whole frames, so the player re-renders at animation-frame rate; `ClipTimeline` is memoised and each label pill is measured once per render rather than twice.

**MaxN tie-break.** `calculate_max_n_for_sequence` orders its per-frame groups by frame, so among equal counts the first frame wins, EventMeasure's default. The Camtrap DP event row says so in its tags.

**`detections.track_id` was added with raw DDL.** Alembic refuses a foreign key on an added column in SQLite and points at batch mode, which would rebuild the whole detections table for one nullable column. SQLite accepts `ADD COLUMN ... REFERENCES ... ON DELETE SET NULL` and enforces it, but the SQLAlchemy inspector parses the stored CREATE TABLE and drops the action of a column-level clause, so `schema_problems()` now reads foreign key actions from `PRAGMA foreign_key_list`, which is what the database enforces. `d660da8ab8fc` is the migration.

**The tracker script.** `ml/inference/tracking_script.py` is the one video detection path (MegaDetector's `process_video` and its Windows crash retry are gone): every `stride`-th source frame with `stride = round(native_fps / fps)`, numbered by absolute source index as `process_video` numbered them, the detector loaded by the megadetector package, BoT-SORT over the sampled frames with SharkTrack's association parameters (match 0.97, buffer two seconds scaled to the fps, no score fusion, no ReID) and the app's own floors on the command line: a track starts at `DEFAULT_COUNTING_THRESHOLD` and keeps boxes down to `MD_OUTPUT_CONFIDENCE_THRESHOLD`, from `app/core/confidence.py` through `_build_tracking_cmd`, so the script holds no copy that could drift (`test_tracking_cmd_carries_the_apps_confidence_floors`). SharkTrack's false-positive filter (a track shorter than one second or nearly static is dropped unless its best box is confident enough) runs for every detector; its two numbers come from the detector's catalog `domain` through `app/ml/track_filter.py`: SharkTrack's own 0.08 of the frame and 0.7 under water, where a static box is almost always false, and 0.06 and 0.5 on a camera trap, where a still animal is ordinary. Measured on 2026-09-14 (`TRACKING_BENCHMARK_RESULTS.md`): with no filter the app's track counts were 49% exact on held-out PanAf clips at 3 fps; SharkTrack's values reach 70% but empty 9% of the clips of a resting animal (the track is deleted, the clip is filed blank, nothing is reviewed); 0.06 / 0.5 reaches 65% and empties 4%, against 2% with no filter. Until then the filter ran only for the four underwater detectors, behind a boolean `track_filter` flag that the domain field replaced. The results JSON `info` records the floors and the two filter values. The sampling is not `process_video`'s: it turned `--time_sample 1/fps` into `int(seconds * native_fps)` and so took every 9th frame of a 29.97 fps clip at 3 fps (3.33 a second), where `round` takes every 10th. A project analysed before tracking has a denser `frames_processed` than one analysed after; nothing reads the stride back, so both ingest the same way.

**The tracker is ours, and MIT.** Until 2026-11-09 the script ran ultralytics' BoT-SORT, which is AGPL-3.0 and put that licence on every video analysis. `ml/inference/botsort.py` replaced it: the original MIT BoT-SORT (Nir Aharon 2022, on ByteTrack, Yifu Zhang 2021, both notices in the file header), cut down to IoU association, the xywh Kalman filter and sparse optical flow camera motion. It gives the same output as ultralytics 8.3.177; where the two implementations differed it follows ultralytics, and its docstring lists those points. Do not tidy them, nor ByteTrack's list order (a lost track expired on one frame can still be found on the next): any of it changes tracks. The match was proved on 2026-11-09 by feeding both trackers the same detections and frames, frame by frame, on camera trap clips and the BRUV drops; the harness and the clips are on the external drive under `new-tracker-match/`. Rerun it there after any change to `botsort.py`. `scipy` and `lap` are pinned in every detector env for it, and sit in the dev block of `requirements.txt` for its tests (`tests/ml/test_botsort.py`), excluded from the bundled backend in `backend.spec`.

**It decodes through an ffmpeg pipe, not MegaDetector's `video_utils`.** The script asks ffmpeg for every stride-th source frame (`select=not(mod(n,stride))`, `-fps_mode passthrough`, so output frame `i` is source frame `i * stride`) at most 1920 px on the long edge as raw BGR (the cover's cap, so a track's crop matches a card cut from the cover). Every box is normalised, so the decode size never reaches the database. ffmpeg ships in the envs as a conda-forge package like exiftool, pinned to 9.0.1 because the script depends on its flags, and is resolved from the detector's env by `utils/ffmpeg_bin.py`, PATH as the dev fallback. OpenCV still reads the header (fps, frame count, size).

**`n` only counts source frames with `-reinit_filter 0`.** When the frames of a clip change shape part way, ffmpeg rebuilds its filter chain and the select filter's `n` starts again at 0. Trail-camera MJPEG AVIs do this on every clip (frames 0 and 1 are `yuvj422p`, the rest `yuvj420p`, see "Mixed pixel format videos"), and a change of resolution does the same. From 7.20.0 until 2026-11-16 a stride of 5 therefore read source frames 0, 2, 7, 12 and filed them as 0, 5, 10, 15: boxes stored on a frame the detector never saw, crops classified on a later moment, and a last box past the end of the clip that got no species. Nothing failed, which is why it took a user's files to find. The option (`FFMPEG_KEEP_FRAME_COUNT` in `video_iter.py`) builds the chain once and converts later frames into it. It is in both commands that pick by `n`: the detector's pipe and the viewer's chunk decode (`frames_seek_cmd`). A new ffmpeg command that selects by `n` needs it too. Deployments analysed in between keep the shifted numbers until they are analysed again.

Using Dan's `run_callback_on_frames` instead was measured on 2026-09-13 (M1 Pro, MPS, SharkTrack at 3 fps, whole files), before deciding to keep the pipe:

| | 81 min 1080p drop | 65 min 4K drop | CPU cores |
|---|---|---|---|
| `video_utils` as is | 17.5 min | 26.1 min | 2.4 to 3.5 |
| `video_utils` in a decode thread, `grab()` for skipped frames | 11.9 min | 14.7 min | 3.2 to 4.6 |
| ffmpeg pipe | 12.6 min | 12.4 min | 0.9 |

The pipe wins because ffmpeg is a separate process that decodes the next frame while the detector works on this one; `video_utils` decodes in the detector's thread and `read()`s every frame it then skips. Given a thread and `grab()` (neither is in the package) it matches the pipe at 1080p and stays 18% slower at 4K. What users see is the same: MaxN identical in every comparison, box counts within 1% (14,399 against 14,253 on the 1080p drop), identical frame numbers over 37,260 frames, and the same result on rotated, variable frame rate, truncated, MPEG-4 part 2 and 10-bit HEVC clips. Two differences favour the pipe: colours match a BT.709 reference (48 to 58 dB, where OpenCV's conversion is off by up to 4.8/255), and it decodes the Bushnell AVIs `video_utils` corrupts (below). A file that will not open raises `AttributeError` inside `run_callback_on_frames`; the script writes a failure entry for it before decoding. In lines the choice is small either way: the pipe is ~60 lines of the script, `video_utils` with its thread would be ~45, and the detector, tracker, filter, crops and JSON (~580 lines) are ours under both. ffmpeg stays in the app regardless, for the viewer's frames. **Only boxes of a surviving track are written**, so the tracker's thresholds are the storage floor and a 90-minute reef video does not store hundreds of thousands of noise rows. One loader, the megadetector package's `load_detector`, for every detector (see "Every detector loads through the megadetector package" below). The script runs with `python -P`: its own directory holds the app's `megadetector.py` wrapper, which Python would otherwise find before the package; it loads the siblings `video_iter`, `scoring` and `crop_box` by file path for the same reason. It prints the `PTDetector using device` line the app reads its compute device from. Progress is tqdm over every sampled frame of the run, which `_stream_process` already parses; the per-video log line says "of", not "/", because the parser reads `n/N` off any line.

**The results JSON is written verified.** Through `write_json_verified` itself: `verified_json.py` has no `app.*` imports, so the script loads it by path like `crop_box`, and the backend and the script share one writer.

**A frame the detector fails on is left out, and said.** `_Detector.detect` returns None for a failure the package reports, which is not "no animals": the frame is not listed in `frames_processed` and the tracker never sees it, so a track bridges it like any gap between samples. The video's JSON entry carries `frames_failed`, the ingest hands it on (`PipelineResult.video_frame_failures`) and the worker writes a `video_frames_failed` warning on the deployment ("3 of 360 frames could not be analysed"). It is the one warning about a file that was ingested, so the run modal does not count it as a skipped file. A video the detector failed on throughout stops the run with an error: its frames decoded, so the detector is broken, not the video (2026-11-24, a torch update on macOS failed every frame with a box and the run completed without the animals).

### Every detector loads through the megadetector package

There is one detection runtime. `load_detector` reads MegaDetector `.pt` files, RF-DETR `.pth` files (the Community Fish Detector) and plain ultralytics checkpoints such as SharkTrack, on both the image path (`run_detector_batch`) and the video path (`tracking_script.py`). Until 2026-09-11 SharkTrack had a second loader of its own, selected by a catalog field `detector_runtime`, because the package's `PTDetector` asserts class indices in `{0,1,2}` and adds one, which would have stored every shark as `animal`. That was unnecessary: the package has a supported mechanism for exactly this, and Dan uses it for his own models, `MD1000-SORREL-0-0` carrying `{'model_type': 'ultralytics', 'image_size': 960, ...}`.

A model the package does not already know needs **both** halves, and neither is optional:

1. **`model_type` in the weights' embedded metadata**, written with the package's own `add_metadata_to_megadetector_model_file`. SharkTrack ships `{"metadata_format_version": 1.0, "model_version_string": "sharktrack-1.0", "model_type": "ultralytics", "image_size": 640}`.
2. **`class_mapping` in the catalog**, handed over as `--class_mapping_filename` (images) or `--class_mapping` (video). Both reach the package as its `class_mapping_filename` option, which sets the names and makes it use the model's class ids as they are.

**Without the metadata the package decodes a YOLOv8 head through its YOLOv5 path and produces confident nonsense, with no error.** Measured on SharkTrack's own weights before stamping: categories like `19262` and confidences like `56580.871`, in a perfectly well-formed results file. This is why a re-upload of these weights must always be stamped; nothing in the app can detect that it was not.

**Never put a version-like token in a weights filename.** The package derives a model version from the filename and its version table *overrides* the file's own declared `model_type`. `sharktrack-v2.pt` matched `v2.0.0`, chose `model_type: tf` and crashed; `sharktrack-v3.pt` the same via `v3.0.0`. Every shipped filename was checked and resolves to `unknown`, which is what you want.

**The switch changed no counts.** SharkTrack's `sample.mp4` and a 30 s many-sharks clip, run through the old ultralytics loader and the new package path: identical box counts (41 and 136), track counts (7 and 7) and MaxN (3 and 3), with zero frames whose box count differed. 176 of 177 boxes agree above 0.99 IoU. The one exception is a BoT-SORT association flip where two animals cross: the same detection (confidence identical to three decimals) joined a different track, so its Kalman-smoothed position moved. Confidences differ by at most 0.001 between the two preprocessing paths, and that is enough to flip an association at a crossing. Counts, which is what the app reports, are unaffected. The package costs about 25% more per frame than ultralytics direct (20.4 vs 16.3 ms on MPS), roughly a minute per video hour against five minutes of decode.

Consequences worth knowing: SharkTrack now analyses photos as well as video, so the guard that refused them is gone. A MegaDetector run still writes `1/2/3`, pinned by a regression run and by `tests/ml/test_tracking_script.py`.

**Environments.** The Community Fish Detector lives in `env-marine` (`ml/envs/marine/`): the same megadetector as the other detector envs, `rfdetr` 1.10.0 with `transformers` and `supervision` pinned to what it resolved on the first build, ffmpeg 9.0.1, opencv-python 5.0.0.93, and `lap` and `scipy` for the tracker. OpenCV is pinned in the base env too: megadetector only sets a floor, so unpinned builds silently moved from 4.x to the 5.0 major on 2026-07-02. `lap` and `scipy` are pinned in every env a detector runs in, since the tracking script runs inside the detector's env and imports both; the viewer's on-demand frame decode reads its ffmpeg from the base env (`APP_ENV` in `utils/ffmpeg_bin.py`), the one every install has. Detectors take their env from the manifest (`MegaDetectorV1000(..., env_name=manifest.env)`), as classifiers always did; there is no default.

**The ultralytics env and the licence step.** The models whose weights load through the ultralytics package (AGPL-3.0) run in `env-ultralytics` and nowhere else: SharkTrack, MDv1000-larch and -sorrel (megadetector's `model_type: ultralytics` path) and the YOLOv8 classifiers NAM-ADS-v1, NZI-ADS-v1 and TKM-ADS-v1. No other env carries the package (`test_ultralytics_is_installed_only_in_its_own_env`), so a user who never picks one of them never gets it. One env serves detectors and classifiers: it is a detector env (the tracking script runs in it) and the three classifiers need nothing beyond torch, PIL, OpenCV and ultralytics; on macOS it is 2.2 GB and all three classifiers matched their recorded top-5 in it on 2026-11-09 (`scripts/test_models.py`). The gate's key is the env name, not a list of ids: a model asks for the licence step when its catalog `env` is `ultralytics` (`app/ml/agpl_acceptance.py`), and `test_exactly_the_ultralytics_models_run_in_the_ultralytics_env` keeps the catalog honest. Acceptance is once per installation, a self-explaining `.agpl-accepted` in the user data dir, removed by "Reset app" (a fresh install asks again; the revocation opt-out, a fact about the network, survives). Two doors build the env and both check it: `POST /api/ml/models/{id}/prepare` refuses with 409 and `error_kind: agpl_acceptance_required` until `POST /api/ml/accept-agpl` has run, and `backend --setup` refuses until it is given `--accept-agpl`. In the UI every prepare goes through `useModelPrepare`, which turns that 409 into `AgplLicenceDialog` and retries after the user accepts; the weights-only and env-only prepare routes, which nothing called, were removed so there is no third door. There is no gate on the run path: a project that already used larch or sorrel finds `env-ultralytics` missing after the update, the readiness check reports it, and setting it up goes through the prepare route. The gate reads `env` from the ML router's manifest cache, which the startup catalog sync refreshes when it finishes (`refresh_manifest_cache`); without that, the first launch after an update kept a moved model's old env, and skipped the licence step, until the next launch. Moving ultralytics out of the base, marine and pytorch YAMLs offers every existing user one rebuild of those envs; the release notes must say so.

**Categories on relabel.** The label picker sends `"animal"` beside every species label. A species label now leaves the category as the detector said it (`"elasmobranch"`, `"fish"`, `"animal"`); only a person or vehicle box (`NON_WILDLIFE_CATEGORIES` in `label_exclusion.py`) moves to the wildlife category with the label. Any category that is not person or vehicle takes the animal colour on both sides.

**MaxN frame and times.** `SequenceObservation.max_n_frame_number` is the frame the AI's MaxN was counted on. Its wall-clock time, and the species' first arrival in the sequence, are derived on request (`frame_time` in `utils/media_dates.py`, `first_arrivals` in `crud/sequence_observation.py`) and never stored, so the date adjustments that rewrite file times keep them right. `counts.csv` carries `max_n_frame`, `max_n_time` and `first_arrival_time` after `count`.

**Exports.** `addaxai-detections.csv`, the XLSX sheet, `addaxai-frames.csv` and `addaxai-recognitions.json` carry `track_id`, the tracker's own number within the clip (`track_key`), so the recognition file reads as the run's results.json and re-ingests to the same tracks. The detections table is one row per card, and for a video it carries the track's span (`track_start_frame` to `track_duration_seconds`, read off the `Track` row, times through `frame_time`). The frames table (`iter_frames_rows`) holds every box of the tracks whose card is in the detections table, one row per box, with `is_representative` (`detection_visibility.is_representative`) on the card: the player's gate, a track is in or out as a whole by its card, so a weak frame of a kept track is in. It is a generator, written row by row (`export_formats.write_delimited`), CSV / TSV only and never a workbook sheet, because a marine project's frames outgrow Excel and memory. It reads the boxes for 900 videos per query (`iter_id_chunks`, as the photo tables batch their file ids), so 10,000 short clips are 46 queries instead of 20,000, and streams each query with `yield_per`, so an hour-long clip never sits in memory whole; the tracks in scope are filtered in Python, not sent as an `IN` list that a clip of thousands of tracks would push past SQLite's parameter limit. Measured on synthetic projects of 900,000 boxes: peak memory is set by the card scope every table shares (`get_scoped_detection_rows`), not by the box count. The projects endpoint writes it to a temporary file inside the request and streams that file back, since building it in the response body would read through a session `get_db` has already closed; an export without videos gets 204 and a folder run no file. The table endpoints are plain `def`, so their blocking work runs in FastAPI's threadpool instead of freezing the event loop. `addaxai-files.csv` names every label of a file in `all_labels`, and `counts.csv` names the MaxN file and its seconds into the clip (`max_n_file_id`, `max_n_offset_seconds`), one frames-to-seconds rule (`_seconds_at`). Camtrap DP has no frame or track field; its maintainers describe a tracked animal as one media-level observation, and that is what `build_camtrap_dp_tables` writes per track: `eventStart`/`eventEnd` from the track's span through `frame_time`, the representative box, `individualID = <mediaID>_<track_key>`, `count 1`, the frames as `observationTags` (`frameStart|frameEnd|bboxFrame|frameRate`). The sequence row per species carries `countMethod:MaxN|maxnMediaID|maxnFrame`, the way the BRUV manuals record where a MaxN was made. GBIF ingests the sequence rows only, which is what the GBIF guide recommends.

Pinned by `tests/models/test_track.py`, `tests/ml/test_track_summaries.py`, `tests/ml/test_tracking_script.py`, `tests/ml/test_detection_command.py`, `tests/integration/test_tracking_ingest.py`, `tests/ml/test_detection_visibility.py`, `tests/test_crop_service.py`, `tests/services/test_video_frame_service.py`, `tests/test_max_n.py`, `tests/api/test_track_cascade.py`, `tests/api/test_file_verify_rejects.py`, `tests/api/test_file_image_frame.py`, `tests/api/test_export.py`, `tests/db/test_migration_data.py`, `tests/ml/test_detector_env.py`, `tests/ml/test_botsort.py`, `tests/ml/test_agpl_acceptance.py` and `tests/test_frame_time.py`.

## Media copies of videos

The folder-run Save step copies a video as the file it is, whole and under its own name, the same as an image. Until 2026-09-03 it wrote the best-frame JPEG only (`<stem>_still.jpg`), to keep the output small and to give boxes and blur a picture to land on. Three users asked for the clips back in the first week of v7: they sort media into species folders to keep the animal clips apart from the junk they delete, which is what legacy v6 did (verified in `v6.37:AddaxAI_GUI.py`, `move_files`: one `shutil.copy2` for images and videos alike; visualise, crop and plot were images only and warned as much). One rule, said on the Save step in the same words: copies are your files; boxes and blur are drawn on images, and a video gets a still with the boxes beside it.

**Blur is the one exception.** A blurred still beside the unblurred clip it came from is no anonymisation, so with blur on a video is written as its blurred still only. `videos_as_stills` on `separate_into_folders` and `build_output_preview` carries it, the worker passes `anonymise` into it, and the blur row's caption says so. Nothing else sets it; do not grow it into a general "videos as stills" toggle unless someone asks.

**The container is copied by separation even in deferred mode.** When boxes or blur run, separation normally plans the destinations and leaves the bytes to `annotated_copies` (`place_files=False`). That module only writes JPEGs, so it can put the still beside a video but never the video itself: `separate_into_folders` copies any non-image destination regardless of `place_files`, and `annotated_copies` skips the plain-copy fallback for a placed container (nothing to draw means no still, not a missing file). Separation allocates the still's name too (`<container stem>_still.jpg`, through the same `_unique_destination` and `reserved` set as every other name) and records it on the context for annotation to read. A `.jpg` suffix swap collided with cameras that shoot `DSCF0100.jpg` beside `DSCF0100.mp4`, and an unreserved `_still` name let two clips with one stem (`clip.mp4`, `clip.MOV`) or a photo named like a still overwrite it, silently.

**Placement is decided by the cards, the still is the cover.** The folder a clip lands in comes from the same visible-surface rule as its cards and its row in the Files export (see "What a file is about"): its strongest track. The still beside the copy is the cover frame with the boxes on that frame drawn (`annotated_copies` draws by `frame_number == best_frame_number`, tracked or not), so a clip filed under a species whose track never crosses the cover gets a still that does not show it. That is the honest picture of the clip, not of the track; a still per track was considered and left out (nobody asked, and the cards are on the Labels page). No EXIF tags go into containers (`is_image_path`).

**There is no move mode, and the dead one was removed.** Legacy offered move; v7 never wired it up and the branch went with this change. Four reasons, all in the code: the worker wipes `addaxai-media` before every re-save using the marker as proof of ownership, so moved originals would be deleted one save later; the output folder defaults to the source folder, so a move would move originals into a subfolder of themselves while the recognition JSON's relative paths, the detection checkpoint and the video-frame cache all hang off the source tree; across drives `shutil.move` is copy plus delete anyway; and the FAQ and the Save step promise originals are never moved. A user who wants the source gone deletes it themselves, once, after checking the copies.

**Cost to know.** Re-saving wipes and re-copies every clip. Cancel is checked between modules and, through the per-file progress callback in `_make_file_progress_cb`, before every file inside the two copying modules, so a cancel lands within one file. Pinned by the video tests in `tests/ml/test_separate_folders_placement.py`, `tests/ml/test_annotated_copies.py`, `tests/ml/test_output_preview.py`, the `anonymise` preview test in `tests/api/test_folder_runs.py` and the worker end-to-end tests in `tests/test_save_outputs_worker.py`.

## Metadata in media copies

Two kinds of copy, one writer. A plain copy is `shutil.copy2`, so it carries every byte of the original's metadata, and `ExifBatch.write` (`ml/postprocessing_outputs/_exif_writer.py`) then adds AddaxAI's tags in place: the species as `XMP-dc:Subject`, a caption in `ImageDescription`, the app and models in `Software`, the detections as JSON in `UserComment`. The tags name the boxes that decide the file's folder (`passing_detections_for_file` in `_label_filter.py`, the one query for which boxes of a file count): no rejected box, and for a video one box per track. Pinned by `tests/ml/test_media_tags.py`. A copy with boxes or blur is re-encoded by Pillow in `annotated_copies.py`, which strips everything on save; the source EXIF block is passed back to the save, and the same `write` is then called with `source=`, which turns it into one exiftool run that copies every tag and the colour profile from the original, deletes the embedded thumbnail and preview, and writes AddaxAI's tags, in that order. Every tag the call writes is excluded from the copy (`--TAG`), because for a list tag like the subject an assignment made after a copy appends instead of replacing.

Three rules follow. A re-encoded copy carries no embedded preview of the original: the thumbnail shows the original pixels, so a blurred copy would still show the person in a photo manager's grid (that hole predated the copy step: the EXIF pass-through alone carried IFD1). AddaxAI's tags replace what the original carried under the same names, the subject list included, on both kinds of copy. A video written as its blurred still gets no camera metadata, because its source is the app's frame grab. The Pillow pass-through stays as the fallback: a failed exiftool call (logged per file, the run goes on) leaves a copy with its camera EXIF. A preview inside maker notes cannot be deleted, exiftool zeroes it and warns, which serves the same purpose. Pinned by the two metadata tests in `tests/ml/test_annotated_copies.py`.

## Image copies from a project

A project's "Image copies" export (`POST /api/projects/{id}/export/media/prepare`) is the folder-run save-outputs job with only the media modules ticked. Same worker, same three modules, same marker-and-wipe rule in `addaxai-media`. The two surfaces share everything but the submit, and each shared thing has exactly one owner.

**The options: `MediaOptions`** (`api/schemas/export.py`). The nine media knobs plus the four file filters (liked only, verified only, date from, date to). `SaveOutputsRequest` inherits it, so a folder run sends the filters like a project does; `MediaExportOptions` adds `deployment_ids`, which a folder run never sends. On the frontend the same fields are one state object (`SeparateState` in `pages/folder-run/save/media-options.ts`), one mapper (`mediaRequestFields`) and one hook (`useMediaOptions`), which the folder-run form composes and the dialog uses directly. There is no second place that builds a media request.

**Which files: `MediaScope`** (`ml/postprocessing_outputs/_scope.py`). Deployment ids, liked only, verified only, a date range. The worker and the preview endpoint build it once (`from_payload`) and pass the same object to `separate_into_folders`, `write_annotated_copies` and `build_output_preview`. That is not tidiness: annotation writes any in-scope file that separation did not place to a fallback name at the media root, so a module with a wider scope than its sibling leaks files there. `tests/ml/test_media_scope_parity.py` runs all three under every filter and asserts one file set. The sequence vote (`build_sequence_primary_labels`) takes the deployment part only: a burst is judged on all its files, the filters decide which of them are copied, so a liked-only export files a photo under the species the whole burst was verified as. The file predicates themselves live in `api/crud/file_filters.py`, shared with the Labels page, so "inclusive on whole days" and "no capture time drops out under a date filter" are one rule.

**Where they land: `keeps_deployment_folder(project.mode)`** (`separate_folders.py`). A folder run keeps subfolders relative to the folder it analysed. A project has many deployments, often with the same internal layout (`100RECNX`), so `build_deployment_folders(..., parent_as_root=True)` makes each deployment folder's own name the first subfolder: `wolf/CAM07/100RECNX/`. The rule follows the mode, not the deployment count: a count-based rule would flip a one-camera project's layout the day a second camera is added. The worker and the preview endpoint both call it, so the preview shows the tree the save writes. `Path.parent` only, never `resolve()`. Same-named deployment folders merge and fall back to the `_2` suffix.

**One preview endpoint.** `POST /api/projects/{id}/export/media/preview` serves the folder-run Save step and the dialog; the old `/api/folder-runs/{id}/output-preview` is gone. The deployment picker in the form shows itself only when the project has more than one deployment, which is why no frontend code asks what mode the project is in.

Two server-side guards worth knowing. An explicit empty `deployment_ids` is refused with 422, because `resolve_scope_deployment_ids` reads an empty list as "whole project" and an empty export would still wipe a previous one; the form never sends it (`nothingInScope`), and keeps Start / Save off while the preview counts zero files in scope (`hasFilesToCopy` in `useMediaOptions`), for the same reason. And the prepare endpoint sends `run_readme: False` explicitly: the worker defaults that key to on for payloads that predate it, and a run-info file in the user's chosen folder is not what they asked for.

## Project exports write into a folder

Every export on the project Export page goes through one dialog shell, `frontend/src/components/export/ExportDialog.tsx`: deployment picker (hidden for a one-deployment project), the export's own choices, Save in, Start, then progress and the result in the same window. An export supplies only its body, a `start` (a request that returns its result, or a job id the shell follows over the job WebSocket) and a `describeResult`. Do not add a second dialog pattern for a seventh export; give it a body.

On the backend every export request extends `ExportTarget` (`output_dir`, `deployment_ids`) and goes through the same two checks in `routers/export.py`: `_scope` (an explicit empty selection is a 422, because `resolve_scope_deployment_ids` would read it as the whole project) and `_output_dir` (the folder must exist). Files are named `<kind>-<project>-<date>.<ext>` by `export_formats.export_file_name`, so two projects exported into one folder stay apart, and placed through `export_formats.unique_export_path`, which never overwrites: a name that is taken gets `_2` and up. The recognition file is the exception on purpose, it replaces `addaxai-recognitions.json` in each deployment folder because that is the one path Timelapse reads. There are no download endpoints: the browser only ever receives the list of names written.

The table and spatial exports are plain `def` endpoints, like every endpoint that takes a database session, so FastAPI runs them in its thread pool and a large export does not stall other requests. Camtrap DP runs as a job: its worker builds the package in `asyncio.to_thread`.

### Exports stream, they never hold a table

One rule for every table export: rows go from the database to the file one batch at a time, so memory does not grow with the project. Until 2026-10 every table was collected as a list first, and a road-tunnel project with 3.2 million boxes (5,937 videos, every frame stored) ran the export out of memory. Measured on a synthetic project of that shape (6,000 videos, 2.55 million boxes, `backend/scripts/seed_large_video_project.py`): the CSV export went from 7.5 GB peak and 328 s to 343 MB and 6 s, and Camtrap DP, which still read every frame at the time, stayed at about 390 MB.

- **One source.** `iter_scoped_files` yields one file at a time with its boxes (`ScopedFile`), reading the query with `yield_per`. Its regrouping relies on the ORDER BY ending in `File.id` and then the detection order. Every builder (`build_detection_rows`, `build_files_rows`, `build_summary_rows`, `build_spatial_layers`, `CamtrapDpBuilder`) runs its own stream; the big ones return generators, so the combined XLSX runs the scoped query once per sheet, one after the other.
- **Per-batch lookups.** Sequences, camera cells and the excluded-file check are fetched per batch (`_batched`), never as a whole-project dict. **A batch is capped by rows, not files.** Capped by files, a thousand all-frames videos (425 boxes each) were a gigabyte of box objects at once in Camtrap DP; capped by rows, memory is bounded by the batch plus the single largest file.
- **A wide column stays out of the sort.** SQLite writes every selected column of every row to a temp file on the system drive to sort them. `Deployment.warnings` (one entry per unread or undated file) is therefore `deferred` on the model: with 10,848 entries it was 1 MB per row, and a 931,000-file run needed about 950 GB and failed with "database or disk is full" (2026-12-10). The same holds for `File.exif_data`, deferred in the query.
- **Writers count while writing.** `export_formats.write_csv` and `csv_writer` write row by row and return the count. `complete_file` has every table, workbook and recognition JSON written under a `.partial` name and renames it when the write is done, so a failed or cancelled save keeps the earlier file. On Windows that rename is refused while the old file is open in Excel, and the user is told to close it. The XLSX row limit is enforced while appending (`write_xlsx_multi`); openpyxl's write-only mode only assembles the file on `save()`, so a refused workbook leaves nothing behind. There is no separate count query: it would be a second copy of every builder rule.
- **The recognition JSON streams too.** `write_recognition_json` reads a batch of files with their boxes and writes image by image: 300,000 photos went from 2.9 GB to under 0.3 GB. The text is the same as one `json.dump` of the whole object.
- **Camtrap DP** writes its CSVs and thumbnails in one pass into a hidden staging folder inside the output folder, then zips them from disk under a `.partial` name and renames it when complete. Inside the output folder, not the system temp folder: a nearly full system drive failed the export while the chosen folder had room. The output drive briefly holds the uncompressed CSVs next to the ZIP.
- **A refused XLSX deletes its sheets' temp files** (`_discard_sheet_files`). openpyxl only removes them on `save()`, so every refusal used to leave the rows written so far behind, 1.7 GB at the row limit. Event-level rows and `datapackage.json` come after the per-file pass, because they summarise what it saw.

`tests/api/test_export_golden.py` holds snapshots of every table export of a fixture with every case the rules distinguish, and runs them again at batch sizes 1 and 3, so a change in how rows are produced cannot change what they say. `tests/api/test_export_memory.py` (slow) exports one project at two sizes and fails when the peak grows with it (it did on the list-based code: 81 MB to 321 MB for four times the rows; now 43 MB to 44 MB).

## Project packages

A package ("AddaxAI bundle" in the UI and the docs; the code keeps "package") moves one project, or part of it, between computers: `app/services/project_package.py` writes and reads it, `workers/project_package_worker.py` runs the two jobs, `routers/export.py` (`/export/package/size`, `/export/package/prepare`) and `routers/packages.py` (`/preview`, `/import`) are the API. The folder is `<project name>.addaxai-bundle/` with `manifest.json`, `project.db` and optionally `media/<deployment folder>/` (copied whole, `.addaxai` included). The manifest is written last, so a folder without one was never finished and is refused.

**`project.db` is the app's own schema, filled by `INSERT INTO ... SELECT` over an attached database, in both directions.** No serialiser: SQLite keeps the types, and the column lists come from `Base.metadata`, so a new column is carried the day it is added to a model. The schema is built with `upgrade_to_head(database_url)` (the same chain as the live database, which also stamps `alembic_version`; `create_all` would not), on an empty file. That is why `_alembic_config` takes a URL and `alembic/env.py` only falls back to settings when none is set. The file is put back to `journal_mode=DELETE` and vacuumed before hashing: every SQLAlchemy engine runs `set_sqlite_pragma`, which leaves a WAL header behind, and a WAL file cannot be opened read-only from a read-only medium. On import it is attached by plain path, not as a `file:` URI: the session's connection is opened without URI handling, and SQLite then reads a URI as a literal file name on Windows, whose SQLite is built without `SQLITE_USE_URI` (macOS and Debian builds have it, which is how this hid). Only SELECTs touch the attached package and it is in DELETE journal mode, so it needs no read-only flag.

**One rule for the project, sites and deployments, decided at preview, written in one transaction.** Id exists locally: same thing (project and site untouched; deployment skipped or replaced whole, the user's choice). Id absent: inserted with the package's id. A name that must be unique already taken by another id (project name, site name within the project): refused before anything is written. Ids are kept because `.addaxai/projects/<project_id>/` and `best_frame_path` embed them. Sites are inserted with `WHERE NOT EXISTS` rather than `INSERT OR IGNORE`: `OR IGNORE` swallows the unique-name conflict and the deployment insert then fails on its foreign key with no useful message.

**Labels are the one exception, matched by id, else by `(classification_model_id, lower(name))`.** Every machine creates its own builtin, model, rollup and custom rows, so the same label has a different id on each computer, and the package carries every row its detections and observations point at. A `temp.tax_map` translates the pointer on insert (`MIN(id)` per key, because SQLite's `UNIQUE` treats the NULL `project_id` as distinct and duplicates can exist); rows matching nothing are inserted with the package's id and their taxonomy. The local row wins on any difference. Job rows travel too, with `payload`, `result` and `error` nulled (they hold machine paths): nulling `job_id` instead would turn every imported machine box into a "drawn by a person" box (see "Detection threshold and verified override").

**The import runs on the session's own DBAPI connection.** `db.connection().connection.dbapi_connection` after a `db.commit()`, `ATTACH`, then `BEGIN IMMEDIATE`, so the leaf-first `purge_deployment_data` of replaced deployments (through the session) and the raw inserts share one transaction and either all of it lands or none. `COMMIT`, `DETACH` and the temp-table drops happen on that connection before it goes back to the pool, or the next request would inherit an attached database. `isolation_level=None` on the raw connections the export opens, because the module's implicit `BEGIN` collides with an explicit one. The import is refused while any job is running or pending (`has_active_jobs`): it holds the write lock for its whole duration and the engine's busy timeout is 30 s.

**Paths are rewritten with a prefix guard, never resolved.** For each imported deployment the target folder is the package's own `media/<dir>` when it is there, else the local folder it had (replace), else the recorded path unchanged. Photos first, because a member replacing an earlier hand-out with a newer one must end up on the package they still have; the lead's return trip is data-only, so it keeps the lead's folder. The export refuses a destination inside any of its deployment folders (`package_destination`, used by the endpoint and the service): a copy with photos would walk into the package it is writing. `_rewrite_paths` replaces the prefix of `file_path` and `best_frame_path` only on rows that start with the old folder (`relink_deployment` tolerates rows that do not, so they exist), trims a separator left by a drive root, and swaps the other operating system's separators in the tail so a Windows package reads on macOS. Status becomes `needs_relink` and `check_all_deployment_folders` then settles it; a folder that is there comes back `valid` without a click.

**Versions.** `revision_status` is `current`, `older` (a revision on disk that is not head: the package is copied to a temp dir and upgraded before attaching) or `newer` (unknown to `ScriptDirectory`: refused with "update AddaxAI"). The sha256 of `project.db` is checked in the job, not in the preview: hashing a large file on a USB stick does not belong in a request.

**Not done, on purpose.** No merge inside a deployment (a deployment is skipped or replaced whole, and the docs tell teams to divide by camera folder). No media hashing. No cancel of a running import. Folder runs are refused (they depend on their queue row, which is not project data). `deployment_queue` and `audit_log` do not travel. A member's project settings and site renames never reach the lead, because existing parents are not modified.

Pinned by `tests/db/test_project_package.py` (round trips between two real database files, the identity rules, the label remap, the path rewrite, refusals, an older package, the two jobs) and `tests/api/test_packages.py`.

## Mixed pixel format videos (Bushnell AVIs)

Some cameras encode the first one or two frames of every clip in a different pixel format than the rest. Bushnell MJPEG AVIs are the known case with one: frame 0 is `yuvj422p`, every later frame `yuvj420p`. A beta tester's trail camera (2026-11) has two, frames 0 and 1 (`ffprobe -select_streams v:0 -show_entries frame=pix_fmt -of csv=p=0 <file>` shows the transition). OpenCV's FFmpeg wrapper builds its BGR conversion context from the first frame a capture converts and only rebuilds it when the *dimensions* change (`cap_ffmpeg_impl.hpp`, the `img_convert_ctx` condition), never on a pixel format change. Converting one of those head frames and then a later frame on one capture therefore reads the later frame with a wrong plane layout. The symptom differs per platform, which is what made it confusing: Windows and Linux die with an access violation (exit code 3221225477 / SIGSEGV), macOS survives the overread and silently renders corrupted frames (green/blue bands; frame 0 clean, everything after garbage). Every opencv-python from 4.8 to 5.0.0.93 and 4.14.0.94 is affected. The fix ([opencv/opencv#29700](https://github.com/opencv/opencv/pull/29700)) was merged on 2026-08-13 for 4.15.0 and 5.1, neither released at the time of writing; OpenCV has released twice a year since 2022, around new year and around midyear. Plain `ffmpeg` decodes the files fine, so the files are valid and re-encoding them (what beta testers did with HandBrake) merely hides the bug and costs them their file timestamps.

One defence, small:

1. **The first two frames never share a capture with later frames.** `iter_wanted_frames` in `ml/inference/video_iter.py` reads each of the first `ODD_FORMAT_HEAD_FRAMES` (2) frames on a dedicated capture and only `grab()`s them (demux + decode, no conversion) on the shared walk. A capture that converts one head frame, or only frames after the head, never mixes formats. Until 2026-11-16 only frame 0 was read apart, so on the two-frame camera a walk that wanted frame 1 garbled every later frame; that takes sampling every frame, which is why no run met it. The 2 is what the cameras seen so far need, not a law: a camera with three such frames needs the constant raised, or the walk moved to ffmpeg, which converts per frame and has no such limit. This covers every in-process decode surface (best frames, classifier crops, filmstrips) on every platform, with correct full-range colours. `read_frame_by_seek` was already safe: the context is built lazily from the first *converted* frame, so a fresh capture that seeks past frame 0 builds a matching context (verified empirically).
Detection itself no longer meets the bug: the tracking script decodes through ffmpeg, which reads these files fine, and its only OpenCV use is the header read plus frame 0. The Windows retry that `process_video` needed (`OPENCV_VIDEOIO_PRIORITY_FFMPEG=0`, MSMF) went with `process_video` on 2026-09-08. The upstream report ([opencv/opencv#29699](https://github.com/opencv/opencv/issues/29699), filed with a 196 KB stream-copy repro) closed with the fix above; the advisory for other wrappers is [agentmorris/MegaDetector#237](https://github.com/agentmorris/MegaDetector/issues/237). When a fixed OpenCV ships, bump the `opencv-python` pin and retest this on Windows before removing the head-frame captures in `video_iter`.

Pinned by the frame-0 pixel assertions in `tests/ml/test_video_iter.py` and, for the two-frame case, by `test_iter_wanted_frames_survives_two_head_frames_in_another_pixel_format`, which builds such a clip with ffmpeg. The end-to-end proof is a folder run over real Bushnell files on a Windows machine, which is how this was verified.

## Keeping installed models up to date

A model that is already downloaded is never re-fetched by the normal flows: `check_weights_ready` only tests that the weights file exists, so once the `.pt` is on disk, preparing the model downloads nothing. That is fine for weights and wrong for everything else in the repo, because a fixed `inference.py` or a corrected `taxonomy.csv` would never reach anyone who already had the model.

On startup, `ModelCatalogUpdater.sync()` therefore asks HuggingFace for one file listing per **installed** model (a catalog stub with no weights next to it costs no request) and compares it to what is on disk. `find_stale_files` in `backend/app/ml/model_storage.py` is the whole rule:

- **LFS files are skipped.** Those are the weights. HuggingFace's `blob_id` for an LFS file is the hash of the pointer stub rather than of the content, so comparing it would report every install as stale forever, and hashing the real file means reading gigabytes on every launch. Weights are versioned by `model_id` instead: re-uploading weights in place under the same id will not be noticed, so bump the id (`EUR-DF-v1-1` through `v1-4`, `AFR-DFV-v1` to `v2`).
- **Documentation and OS litter are skipped** by basename: `README.md`, `LICENSE`, `LICENSE.md`, `.gitattributes`, `.DS_Store`, `manifest.json`.
- **Everything else is compared by git blob SHA-1**, which is exactly what `blob_id` holds for a non-LFS file, so nothing is downloaded to reach a verdict. That covers `inference.py`, `taxonomy.csv`, `taxon-mapping.csv`, class lists, geofence JSON, `hubconf.py` and the vendored `dinov2/` and `dinov3/` trees with no allowlist to maintain. Covering all of them rather than just the obvious two matters: commits routinely touch several files at once, and shipping half of one leaves new code reading an old data file.

`POST /api/ml/models/{id}/update` recomputes the stale set server-side (a client can never name a path) and downloads only those files, via the `include` and `overwrite` options on the HF downloader. `overwrite` is not decoration: the downloader otherwise skips any file whose byte size already matches, so an upstream edit of the same length would be skipped by the very call that came to replace it.

**Nothing about upstream is recorded on disk.** An earlier design stored an `hf_revision_sha` in the local `manifest.json`, which `write_manifest` then overwrote from the catalog on the next launch, so the check silently never fired and every model was logged as refreshed forever. Comparing the files themselves has no state to fall out of date, works on an install that predates the feature, and self-heals a partial download. Keep it that way: if you add a local-only key to `manifest.json`, you reintroduce that bug.

**`~/AddaxAI/models` is a managed cache, not a source tree.** Editing a model's `inference.py` in place now shows up as an available update on every launch, and applying it overwrites your edit with no backup.

### Environment drift is answered per request, model drift is not

`GET /api/ml/updates` returns two lists and they are computed at different times, on purpose.

`drifted_models` is the startup snapshot in `app.state.model_updates`. Answering it needs HuggingFace, so it cannot be recomputed per request, and `POST /api/ml/models/{id}/update` patches the model it just fixed out of the stored list.

`drifted_envs` is recomputed by `find_drifted_envs()` on every request. It reads a 64-byte sentinel and hashes a 2.7 KB YAML per env, all local, so the cost does not justify a cache, and a cache here is wrong rather than merely stale: rebuilding a drifted env rewrites `.addaxai-yaml-sha256`, but the snapshot kept saying "drifted" until the next launch. The frontend caches the response with `staleTime: Infinity`, so nothing refetched inside a session, but a window reload builds a new query client, asked again, and got the same stale answer. The user was told to rebuild the environment they had just spent a minute rebuilding, over and over, and `EnvRebuildButton` could only hide it with React state that the next reload threw away.

The recomputed list is returned, never written back into `app.state`: the stored snapshot is what the startup log line `N env(s) drifted` described, and it stays that.

`ADDAXAI_DISABLE_MODEL_UPDATES` still covers both. It turns off the whole notice, so env drift must not slip past it on its own. It does not turn off the manifests: see "The catalog we ship as a fallback".

## Reaching HuggingFace through something that is not HuggingFace

`Settings.hf_base_url` is the single source for every HuggingFace request, so a mirror or a company repository manager (Artifactory, Nexus) covers all of them or none. `ADDAXAI_HF_TOKEN` rides along for an endpoint that will not serve anonymously; our own repos are public, so it is unset for everyone else.

**The token has to be attached twice, because two clients do the work.** `huggingface_hub` handles the metadata calls and reads the token itself, but the file downloads are plain `requests`, so a token set only on the first client lists a repo perfectly and 401s every file in it. `hf_auth_headers()` in `hf_downloader.py` is the one helper both raw-HTTP sites use (the downloader session and the taxonomy fetch), and `HfApi(token=...)` is passed explicitly so the value comes from `Settings` rather than from whatever `HF_TOKEN` happens to be. requests drops the header again on a redirect to another host (`Session.rebuild_auth`), which is what keeps a corporate token off `us.aws.cdn.hf.co` when the endpoint is the real HuggingFace.

**Only two of the four calls are fatal on the far end.** `GET /api/models/{repo}/tree/{rev}` (the file listing; huggingface_hub 1.x resolves `list_repo_files` through `list_repo_tree`, not through the older model-info route) and `GET /{repo}/resolve/{rev}/{path}`. `paths-info` only sizes the progress bar, `model_info(files_metadata=True)` only feeds the staleness check, and both are caught and degrade. So a proxy answering those two is enough, which is worth knowing before promising a user their repository manager will work.

### The relay, for networks that block HuggingFace outright

Some web filters forbid `huggingface.co` and `*.hf.co` as a category (a US state laptop on 2026-09-11: "AI content", on every network, hotspot included), and only IT can change that. `infra/hf-relay/worker.js` is our own Cloudflare Worker that forwards requests for the `Addax-Data-Science` repos to huggingface.co, follows the CDN redirect itself and streams the answer back. It stores nothing, so there is no second copy of any model to keep in sync: a fixed `inference.py` on HuggingFace is live through the relay the same second. Its address is `DEFAULT_HF_FALLBACK_ENDPOINT` in `config.py` (`ADDAXAI_HF_FALLBACK_ENDPOINT` overrides it).

`_download_repo_with_relay` in `model_storage.py` is the whole rule. Every download goes to HuggingFace first. Only `NetworkBlockedError`, the block-page signal, sends the same download once through the relay, and only when `Settings.hf_fallback_url` is set, which it is not when the user configured their own mirror through `ADDAXAI_HF_ENDPOINT`: that is where their organisation allows downloads from, and a block page from it must not be answered by routing around it. If the relay cannot help either (blocked too, unreachable, over its daily quota), the *original* error is raised, so the wizard keeps naming huggingface.co, the host IT has to allow, instead of falling back to a generic "Download failed". A plain download failure never reaches the relay. The Worker strips the client's `Authorization` header: our repos are public, and a user's own `HF_TOKEN` must not travel through it.

Not covered, on purpose: the startup staleness check and the catalog's `taxonomy.csv` fetch. Both degrade quietly, and `taxonomy.csv` is in the repo download anyway. A user behind such a filter gets no "update available" notices until IT opens the hosts.

The Worker runs on the free plan (no card; 100,000 requests a day, then it errors until midnight UTC, never a bill). One model download is roughly 15 to 30 requests. Test it locally with `npx wrangler dev --local` in a scratch folder (a `compatibility_date` newer than the local runtime refuses to start), then run the two curl checks from the locked-down docs page against `http://127.0.0.1:8787` and a real `download_repo` with `ADDAXAI_HF_ENDPOINT` pointed at it. Pinned by `tests/ml/test_hf_relay_fallback.py`.

## The catalog we ship as a fallback

`models.json` is bundled by `backend.spec` and read by `_bundled_catalog_path()` when the remote catalog cannot be fetched. **It is a fallback, not a cache: never write the fetched catalog over it.** **The remote does not replace it, it is laid over it**: `merge_catalogs` starts from the shipped entry of every model and puts the remote entry's fields on top, remote-only models as they are. Until 2026-09-14 the remote replaced the file wholesale, so a field the code required had to exist on `main` before the code ran anywhere; a sync from `main` rewrote every installed manifest without `domain` and every video run failed at `track_filter_for`. With the merge a field this build requires is always there for the models it shipped with, the remote still adds models and updates text, and a model added remotely without a required field fails on that model alone, by name. That would turn the one file describing what this build shipped with into a copy of whatever upstream said last, and the guarantee it exists to give (an install can always name its own models) with it.

Without it, a first launch on a network that blocks `raw.githubusercontent.com` downloaded every weight file successfully and then showed no models at all, because `manifest.json` is written from the catalog and from nowhere else, and `ManifestManager` skips any model directory without one. The symptom lands far from the cause, as **"Classification model '<id>' not found"** from `POST /api/projects`.

**`ADDAXAI_DISABLE_MODEL_UPDATES` turns off the network, not the sync.** With it set, `update_model_catalog` builds the updater with `offline=True`: the manifests are written from the shipped file and nothing else, and no URL is opened (no remote catalog, no `taxonomy.csv` fetch, no comparison with HuggingFace, no env drift check). A manifest that differs from the shipped entry is replaced, the same rule as online, so a models folder copied from an older version still gets the fields a newer app needs. Until 2026-11-19 the flag skipped the whole sync, and an admin who set it before the first launch, as the locked-down docs advise, got the weights on disk and no models listed (issue #139). The update notice stays off: the sync's result is not passed on, so a model new in this version is not announced on a machine that may not reach HuggingFace.

## The wheel we ship instead of downloading

`backend/app/ml/pip-wheels/` holds `ultralytics_yolov5-0.1.1-py3-none-any.whl`, the one third-party binary in the repo. `substitute_bundled_wheels` in `environment_manager.py` rewrites the YAML's URL to that local copy when it writes the build copy for micromamba, so the environment build fetches it from disk on every platform.

**Why it cannot be a download.** `megadetector` depends on `ultralytics-yolov5==0.1.1`, whose PyPI release is sdist-only, and that sdist's `setup.py` fetches a README from GitHub at build time, which dies on machines that cannot load the Windows certificate store. So it has to be a wheel, and the only wheel is one we built. Pinning it by URL then created a failure no user could work around: **pip fetches a direct-URL requirement literally**, and `--index-url`, `--extra-index-url` and `--find-links` only steer index resolution. A blocked host therefore kills the whole environment build regardless of configuration. That is what stopped setup in mainland China (2026-08-13): hf-mirror.com answers `/resolve/` with a 308 back to the blocked huggingface.co, so even a correctly configured mirror ended at `WinError 10054`. Every other remote file the app wants goes through `huggingface_hub`, which honours the mirror, which is why this one line was the only casualty.

**The YAMLs still carry the URL and are not edited.** Three reasons, and the first is the load-bearing one: `hash_yaml_file` hashes the *bundled* YAML, so editing those six files would tell every existing user their environment drifted and offer them a rebuild that takes tens of minutes, to install a byte-identical package. The URL also records where the file came from, and the `#sha256=` fragment survives the rewrite, so pip verifies the local copy (confirmed: the installed `direct_url.json` records the hash).

**`Path(__file__).parent` is deliberate**, matching `get_env_yaml_path` and the worker scripts. PyInstaller's `datas = [('app', 'app')]` is a whole-tree copy, so anything under `backend/app/` ships and needs no spec entry, and `electron-builder` copies the entire PyInstaller output through `extraResources`. Nothing else has to be told about a new wheel. Note the directory is `pip-wheels` and not `wheels`, which `.gitignore` would silently swallow.

**A missing wheel raises rather than falling back to the URL.** A fallback would work everywhere except the networks this exists for, so the bug would only ever surface for the users who cannot report it easily.

`tests/ml/test_bundled_wheels.py` keeps the YAML the single source of truth: it reads the filename and sha256 out of every env YAML and checks the shipped file matches, fails if a pinned wheel is absent, and fails if a shipped wheel is pinned by nothing. Change the YAML pin first and the test tells you which file to put in place.

## The micromamba binary and its cache

`environment_manager.py` downloads micromamba itself on first use, into `bin/`. Six rules, each the cure for something users hit.

**Pinned, never `latest`.** `MICROMAMBA_VERSION` plus one sha256 per platform in `_MICROMAMBA_SHA256`, the hashes of the conda-forge archives (listed at `api.anaconda.org/package/conda-forge/micromamba/files`). A download that does not match is refused. It comes straight from `conda.anaconda.org`, where the packages come from too, so a locked-down network has one address less to allow. To bump, change the version, the build number and all five hashes, then build an environment on every platform.

**The version is in the directory, never the filename** (`bin/2.9.0/micromamba`, `.exe` on Windows). A bump therefore reaches existing installs as a missing binary, so they download the new build once instead of keeping the old one forever. The old binary stays until the next Reset; it is 12 MB and deleting it is not worth the code. The filename has to be exactly `micromamba`: micromamba's shell hook takes the basename of `MAMBA_EXE` minus its extension and only activates for `micromamba` or `mamba`. Anything else prints `Error unknown MAMBA_EXE` and leaves the env unactivated, so `micromamba run` and the pip step of `micromamba create` use whichever python is first on PATH. 0d260bb9 named it `micromamba-2.9.0` and broke exactly that; the build only worked where PATH happened to be harmless. `test_the_binary_has_the_name_micromambas_shell_hook_requires` holds the rule.

**Only a build downloads it.** `_create_env` calls `_ensure_runtime_dirs` right before it runs micromamba, and nothing else does. Until December 2026 the constructor did it too, and a manager is also made to only look at envs: the setup status, the env drift check, every analysis. On a network that blocks the download the setup status then answered 500, so the setup screen never opened and the user never saw the real error. A version bump would also have stopped analysis on a computer without internet. `test_a_blocked_download_does_not_break_the_setup_status`.

**One download, written atomically.** Two builds can run at the same time, and both would download micromamba to the same path; the late one then fails, unable to overwrite the copy already running. `_micromamba_lock` serialises the check and the download, and the binary is written to `<name>.download` and renamed into place, so a download that dies half way never counts as installed. `tests/ml/test_micromamba_download.py`.

**Its cache lives in the app's data dir.** `MAMBA_ROOT_PREFIX` is `<user data dir>/mamba`, which Reset wipes. Left alone, micromamba caches packages and the package index in `%APPDATA%\mamba` or `~/.mamba`, outside anything a reinstall or Reset removes and shared with any other conda install. micromamba 2.9.0 segfaults with no output when it parses a malformed shard index (mamba issue #4419, reproduced here by planting one in its cache), and it reuses a cached index for about a day without fetching it again, so a bad cache there would survive anything a user tries. Ordinary damage (truncated, zeroed, random or empty files) is detected and fetched again; only a well-formed index with a wrong value type crashes it. This was the first suspect for the October 2026 crash below; it turned out not to be the cause, and stays because the cache belongs to the app either way.

**On Windows it gets its own C++ runtime.** The Windows micromamba is not self-contained: it imports `msvcp140.dll`, `vcruntime140.dll` and `vcruntime140_1.dll` from the machine, and it is built with toolset 14.44. Code built with 14.40 or newer crashes in `std::mutex` when it loads an older `msvcp140.dll`, so on a machine with an out-of-date Visual C++ Redistributable micromamba dies at start-up with exit 0xC0000005 and prints nothing. That is what users on 7.11.0 to 7.13.0 hit (`micromamba create failed (exit 3221225477): (no output)`, October 2026, Windows 10 and 11, older machines without a GPU): the crash came before micromamba's first line of output, a retry without sharded repodata (7.13.0, since removed) crashed the same way, and the same machines built conda environments fine with Miniconda, which brings its own runtime. Our backend made it the machine's call: PyInstaller's bootloader sets the backend's DLL directory to `_internal` and child processes inherit it, `_internal` has `VCRUNTIME140.dll` (14.38, from Python 3.11.9) but no `msvcp140.dll`, so micromamba took `msvcp140.dll` from `System32`. `_install_vc_runtime` copies the three 14.44 DLLs from `app/ml/vc-runtime/` next to `micromamba.exe`; Windows searches a program's own directory first, so they win over anything on the machine. Proven on a Windows test machine (2026-10-12): with `msvcp140.dll` 14.29 next to `micromamba.exe` it crashed 8 runs out of 8 with 0xC0000005 and no output, the Application log naming `MSVCP140.dll` 14.29 at offset 0x13020 loaded from micromamba's own folder; with the shipped 14.44 DLLs every run worked, a full solve included. The old `msvcp140.dll` alone is enough to crash it. Checked before every build, so a quarantined DLL heals. Provenance and how to replace them: `app/ml/vc-runtime/README.md`. `tests/ml/test_vc_runtime.py`.

## Replacing an installed environment

An installed env is never deleted in place. `EnvironmentManager.retire_env` renames it to `.env-<name>.old-<id>` first and deletes that copy afterwards. The drift rebuild (`run_setup` with `force_envs`) and `get_or_create_env` both go through it.

**Why.** A delete in place stops at the first locked file, and what is left still passes every check. On 2026-11-03 a Windows beta tester clicked "Update now" for `env-addaxai-base`. `rmtree` removed the drift sentinel, `bin\` with exiftool and `conda-meta\`, then stopped at a locked `DLLs\select.pyd`. `run_setup` logged the error and carried on. `python.exe` and `Lib\` were still there, so the boot probe passed, no build ran, and the modal said "Environment updated". From then on every folder scan failed with "exiftool not found", the drift notice never came back, and reinstalling the app could not help because the installer never touches the data folder.

**The rules.**

- A rename is all or nothing. If Windows refuses it, `_rename_with_retries` waits out about 30 s of locks and then raises an error written for the user. The env is untouched and the drift notice stays.
- A copy that cannot be deleted (antivirus still scanning) is only logged. `_create_env` sweeps `.env-<name>.old-*` before every build.
- `/api/setup/status` does not run the boot probe while an install is in progress. The probe starts the env's own python, which keeps the env's DLLs open. The rebuild modal polls every 1.5 s, and its first poll lands within milliseconds of the wipe, which is what locked `select.pyd` in the report above.
- The base env counts as present only when the boot probe passes and both `bundled_exiftool_path()` (`app/utils/exiftool_bin.py`) and `bundled_ffmpeg_path()` (`app/utils/ffmpeg_bin.py`) exist. The probe cannot see either. `run_setup` replaces a base env that fails this check instead of reusing it, so a machine left in the state above repairs itself through the setup wizard at the next launch. The ffmpeg half is also the one forced env update: a base env from before 7.20.0 has no ffmpeg and cannot analyse a video, and the drift notice that offers a rebuild can be closed, so such an env reads as missing and setup rebuilds it at the first launch after the update.

Whether Windows refuses to rename a folder while a DLL inside it is loaded is not established. Both outcomes are safe: a refusal leaves the env whole with a clear error, and a successful rename leaves a copy that is deleted now or swept later.

Pinned by `tests/ml/test_env_retire.py`, the replace tests in `tests/test_setup_cli.py` and `test_status_does_not_probe_the_env_while_an_install_runs`.

## Why the PyTorch index is ours to replace

`ADDAXAI_PYTORCH_INDEX_URL` swaps `https://download.pytorch.org/whl/` in the YAML copy for a mirror, keeping whatever CUDA suffix follows so one replacement covers the cu128 and cu118 lines.

**pip has no index priority**, and that is the whole reason this exists. Every index in the set is equal and pip picks whichever candidate it likes, so a mirror added through `pip.ini` competes with our `--extra-index-url` rather than replacing it. A user in mainland China can configure a fast mirror correctly and still be served the 3.4 GB torch wheel from the slow origin. Our entry is the one thing they cannot remove, so removing it is the only lever that works.

**`--find-links` is not that lever, and the docs used to say it was.** Verified with pip 26: an identical, correctly named wheel in a `--find-links` directory is ignored whenever an index also offers that version (`Downloading ...` from the network), and only used with `--no-index` (`Processing /path/...`). Telling users to drop a pre-downloaded wheel into a folder does nothing. That advice cost a beta tester in China an hour of stalled setup on 2026-08-15 before it was removed.

Unset, the substitution is a no-op, so nothing changes outside China. `tests/ml/test_pytorch_index.py` fails if a shipped YAML ever spells the index differently, since a plain prefix swap would silently miss it.

## What a download leaves behind when it does not finish

Two rules in `download_weights`, and the difference between them is deliberate:

| Outcome | What happens to the model directory |
|---|---|
| Failed | Nothing is removed. A retry fetches only what is missing. |
| Cancelled | Every downloaded file is removed, `manifest.json` is kept. |

**A failed download must not clean up.** `download_file` streams every file to a `.tmp` sibling and only `replace()`s it into place once it is complete and its size matches, so a file sitting at its final path is whole, and the size check at the top of `download_file` skips it next time. There is no resume *within* a file: an interrupted file restarts from byte 0, so what a retry saves is whole files, which for a model is nearly all of the bytes.

This used to `shutil.rmtree` the whole directory. That was written in December 2025 for a downloader that streamed straight to the final path and could therefore leave truncated files behind; the `.tmp` plus atomic rename that landed two weeks later removed that failure mode, and the wipe was never revisited. On 2026-08-12 it cost a beta run twice: one 12 KB `inference.py` that could not resolve `huggingface.co` deleted the 1.13 GB weights file that had downloaded perfectly beside it, so the retry paid for the whole model again, and it deleted `manifest.json`.

**`manifest.json` is never deleted by either path.** It is written from `models.json` by the catalog updater, no HF repo ships one (it is in `_IGNORED_REPO_FILES`), so a download can remove it but nothing except the next launch's `sync()` puts it back. Without it `ManifestManager` skips the directory entirely, and the model is gone from the catalog while its weights sit on disk. The symptom appears far from the cause: `POST /api/projects` refuses with **"Classification model '<id>' not found"**, and because `routers/ml_models.py` holds a process-lifetime `ManifestManager` cache while `routers/projects.py` builds a fresh one per request, the model still lists as installed and still reports "prepared successfully" in the same session. `_clear_downloaded_files` is the one cleanup helper, and the only place that deletes selectively inside a model directory. The Settings reset is not an exception: it removes the whole `models/` tree (`_WIPE_DIRS` in `routers/setup.py`), which the next launch's `sync()` rebuilds from scratch.

**One transient failure no longer fails a whole download.** The `requests` session carries urllib3's default `Retry(total=0)`, so a single DNS or connection blip on any one file used to end the run. `download_file` now makes `_FILE_ATTEMPTS` (3) attempts per file with a 1s then 2s pause, and re-checks `should_cancel` before each retry. Files at or above `_PARALLEL_MIN_BYTES` effectively had a second chance already, since a failed range falls back to a single connection; this gives every file the same. The cost is that a link which dies at 90% repeatedly now re-transfers up to three times instead of failing to the user after one, which is the right trade until someone reports otherwise. Byte-range resume within a file is the real fix and is not built (YAGNI).

Pinned by `tests/ml/test_download_cleanup.py` and the retry tests in `tests/ml/test_hf_downloader.py`.

## Distance estimation

In the app since v7.25.0. The design and the reasons behind it are in `future-plans/depth-estimation.md`. There is no Distances page under Insights; section 10 of the design file says why.

The method is Haucke et al. 2022 as implemented in their own code (https://github.com/timmh/distance-estimation, MIT), so the app can cite it:

1. A depth model (DPT-Hybrid, `Intel/dpt-hybrid-midas` through `transformers`) gives each photo or video frame a picture of relative depth.
2. That picture is lined up with the depth picture of one empty reference frame of the same camera, by a robust straight line (RANSAC) over every pixel the reference does not put at the far limit.
3. Points at a known distance on the reference turn its depth into metres, by a straight line to one over the distance.
4. A box's distance is the 20th percentile of the metres inside it, kept between 1 and 25 m. A box at 25 m gets none.

Two files, both in `ml/inference/` so the script can import its sibling:

- `distance.py` is the maths, numpy only and without a model. It works on the model's own 384 by 384 grid, with boxes and points as fractions. The RANSAC is a numpy copy of scikit-learn's `RANSACRegressor`, which Haucke uses and which env-pytorch does not have; `tests/ml/test_distance.py` checks it against stored scikit-learn answers.
- `distance_script.py` runs in env-pytorch: JSON in, one JSON line per file out, so a caller can save as it goes. A file that cannot be read or lined up gets an error line and the run goes on. A setup that cannot work (model, reference, fewer than two points) stops it.

With `pictures_dir` in its job the script also draws two pictures of the reference frame (`write_pictures`), on the model's grid, which the front end stretches over the photo. They are for the eye only, nothing is measured from them. `depth.png` is the model's own output as colours, relative to that picture and without metres, with the sky transparent: it covers the whole scene and does not depend on the points. `lines.png` is the distances from the points as white lines with a dark edge (`LINE_DISTANCES`: 2 to 10 m, then 15, 20 and 25 m). The lines stop at the far limit because the metres do: the fit runs from the model's output to one over the distance, on points near the camera, and far ground falls below what it calls infinitely far. Labels are not drawn into the picture, which is stretched: the script returns a point per labelled line (`line_labels`) and the front end writes the text.

**The depth model is a catalog category.** `models.json` has a fourth list, `dep`, with the one model (`DPT-HYBRID-MIDAS`, env `pytorch`). Every category and its folder are listed once, in `CATEGORY_DIRS` (`ml/schemas/model_manifest.py`). The loader, the storage paths and the catalog sync all read it. No list route serves `dep`, so the model is in no picker, and the catalog sync does not announce it as a new model. It counts as installed only with `config.json` and `preprocessor_config.json` next to the weights, because `transformers` loads from those. `ml/inference/distance_model.py` finds it and runs a Check.

**The reference of a deployment** is one JSON value, `Deployment.distance_reference`: the reference frame, the points and the fit report of their Check (shape in `api/schemas/distance.py`). The routes are in `api/routers/distance.py`, the rules in `api/crud/distance_reference.py`:

- Files are named by id, not path. A package import and a relink rewrite `files.file_path`, but not paths inside JSON.
- A video frame is named by the video and a frame number. A photo has no frame number.
- At least 3 points, because the leave-one-out error needs 3. A paired deployment is refused, because it is two cameras.
- Save stores the fit the front end got from Check. The front end offers Save only after a Check of exactly these points. The backend can only check that the fit has one row per point: computing the fit again would load the model a second time.
- Check answers with a stream of lines (NDJSON, read by `lib/ndjson-stream.ts`, the same reader as the Labels sort): progress while the model loads and after every picture, then the result or an error. `distance_model.check_reference` yields those steps from the script's `REFERENCE_PICTURE:` lines, and ends the script when the browser stops listening or after `CHECK_TIMEOUT_S`. Everything that refuses a Check does so before the stream starts, with a status code. It is refused with a 409 while any job runs. When the model or its environment is missing, it answers 409 with `error_kind: "model_setup_required"` and what is missing (`needs_weights`, `needs_env`). `ModelSetupDialog` then lists what the setup will do and downloads only after "Set up". It is the one setup window of the app: a project's missing models go through it too (`ModelSetupRequiredDialog` only decides when to ask), one model after the other, on the shared "Preparing model" screen. The Check or the run follows by itself when the setup is done.
- A split does not copy the reference. A child deployment starts without one.

**The reference dialog** (`DistanceReferenceDialog.tsx`) is four steps: Camera (one camera at one position? with 16 pictures spread over the deployment, `spreadOverTime`), Reference image, Points, Check and save. Every step has the same parts in the same places: header with the deployment's name and the step bar, the step's heading with a short caption, the media, a panel of `DetailCard`s (the cards of the Labels viewers) that starts, on every picture step, with the picture on screen in `PictureCard`, the card the Files and Detections viewers share, one message slot under them, and a footer with Back and the one main action, which Enter also does, with an outline alternative next to it on steps 1 (split) and 4 (save and next). The steps and their texts are one list, `REFERENCE_STEPS` in `lib/distance-reference.ts`. Step 1 shows the sheet of pictures, the other three one large picture. The design and its reasons are in section 5.4 of the design file. What the code has to keep true:

- Every step is clickable at any time. There is no gate to maintain: a step that lacks something says so.
- The reference image is the picture on screen when step 2 is left, by any way out (`goToStep`). The step opens on the saved one or on the app's proposal (`propose_reference`), and warns when the picture is not empty and when going on would replace a saved one. The file list carries `empty` and `midday` per picture for that and for the "Show only empties around midday" switch; `midday` uses the hours of the proposal (`_DAYLIGHT_HOURS`), so the two cannot disagree.
- On the Check step a Check starts by itself whenever there is no result for the points on screen, saved points included (their fit is stored, their layers are not). There is no Check button. `attempted` remembers what the last Check was started on, so one that failed or was refused (the model setup was cancelled) does not start again in a loop: its error message offers "Try again". The Check step shows the reference image only (`canBrowse`), and only the Points step draws the points.
- One message at a time: the step's most serious one (no warning on the points: the advice is the fixed "Tips" card, and how good they are is the error table of step 4). A control that does not apply is disabled, not hidden, so the panel does not jump.
- Closing asks only when the draft differs from how it opened. Remove is in the deployment's info sheet, behind a confirmation, because it also removes the distances.
- The step bar is `ui/step-bar.tsx`, shared with the folder run. It only draws; which steps are reachable is the caller's rule.
- "Save and next deployment" goes to the next row of the table as sorted and filtered (`nextForReference`), skipping paired deployments. Estimating is not in the dialog: the Deployments page does it for one deployment or for all.

**The run** gives every box that counts a distance, in `detections.distance_m`. One rule decides what needs one: a box without a distance still needs one. There is no list of pending work and no version per box. The rules are in `api/crud/distance_estimate.py`:

- A box counts when it passes `threshold_or_verified`, on every analysed frame of a video. A file to estimate holds at least one such box without a distance, and the run sends all boxes of that file without one, also the weak ones.
- A box at the far limit stores 25.0, read as "25 m or more", so NULL only ever means "not estimated".
- A distance is emptied where it stops being true: a moved box (`crud/detection.update_detection`), other reference points or a removed reference (`crud/distance_reference`), a split (`crud/deployment_split`). A drawn box and a re-analysed deployment start without one. Re-analysis makes a new deployment row, so the reference points are lost with it.
- The status per deployment (`none`, `to_estimate`, `estimated`) and the number of files to estimate come from one query, on `bulk-stats`, only for deployments with a reference. The number is not shown: it decides which deployments "Estimate distances" runs. Until 2026-12-04 a fourth status, "12 files to estimate", told a deployment with some distances from one without any; for the user both ask for the same run.

`POST /api/projects/{project_id}/distances/estimate` starts the job `distance_estimation` (`workers/distance_worker.py`) for a list of deployment ids: one from a row menu or the sheet, or the selection of the Deployments table. Those without files to estimate are skipped (`deployments_to_estimate`), so a selection may be mixed; the page shows how many will run (`runnableIds` in `lib/distance-status.ts`). It answers 422 when none has work. One script process per deployment. `distance_model.estimate` reads the script's result file while it grows and hands over batches of 25 files, which the worker saves and commits, so Cancel keeps what is done and the next run does the rest. A file the script cannot read keeps empty boxes and is counted in the summary, which names the first ten (`LISTED_FILES`) with a plain reason: "file not found", "some frames could not be read" or "could not be read". The reason follows one rule on the file (`unread_file`: is it on disk, did some frames give distances), not a reading of the script's error text, which stays in the log.

The progress window is `DistanceRunModal`, in the project layout, so it blocks every project page and comes back after a reload. Its running part, `RunProgress`, is shared with the analysis window.

Starting an analysis, a distance run, a Check, and saving or removing reference points are all refused with a 409 while any job runs (`has_active_jobs`). After a reload a run may go on with no window open yet, and these would compete for the graphics chip or change what the run reads.

**Where the distance shows.** One text rule, "12 m" in whole metres and "25+ m" at the far limit, written twice: `formatBoxDistance` (`frontend/src/lib/distance-reference.ts`) and `format_box_distance` (`ml/inference/distance.py`). Both round half a metre up, so the two cannot disagree on 12.5.

- The box label. `computePillLayout` (`lib/detection-overlay.ts`) returns the label as `lines`: the category, the species when there is one, the distance when there is one. Every renderer (Konva, SVG, 2D canvas) draws each line at `lineY(i)` and decides nothing else, and the annotated image copies build the same list in `_compute_pill_layout`. A new line is one entry there, not a branch in five renderers. The Labels grid cards do not show the distance, so the grid payload does not carry it.
- The exports. `distance_m` with one decimal is the last column of Detections and Frames, 25.0 meaning 25 m or more and empty meaning not estimated. Deployments ends with `distance_reference_points` and `distance_average_error_m` (the dialog's "average error", stored as `expected_error_m` in the fit). All three were appended, so no column moved. Camtrap DP writes the distance as `individualPositionRadius` on the per-box media rows, empty at the far limit, because "25 m or more" is not a distance a density analysis may use. Folder runs drop `distance_m` through `OMITTED_COLUMNS`.

**Checking the accuracy.** `scripts/check_distance_accuracy.py` runs the script on a test set with measured distances and prints the error per camera, light and distance range. The test set is not in the repo; the docstring describes its layout. Run it after any change to the model or `distance.py` and compare with the regression figure in section 4 of the design file (Lindenthal camera B: 0.90 m mean error by day, 0.86 m at night, within 15 m).

## Where a species model's boxes come from

Every classification model answers one question in the catalog, `boxes_from`, and `app/ml/box_source.py` is its only reader (`lib/box-source.ts` on the front end):

| `boxes_from` | Who makes the boxes | Models |
|---|---|---|
| `detector` (default, may be absent) | The project's detector. The model names the species in each crop through its `inference.py`. | Every crop classifier |
| `full_image` | Nobody: one box covering the frame is synthesised (`ml/full_image_detection.py`), and the crop classifier labels it. | AHDRIFT-v1, SAC-DMO-v1 |
| `self` | The model itself. It is a detector whose classes are species, so its weights run through the detection runtime and no crop classifier runs. | One-stage models such as PyrVision |

**Why such a model is a classification model and not a detector.** As a detector its species would be stored in `Detection.category` with no label. Everything that knows about species reads the label and the project's classification model: the taxonomy, species selection, the track vote, smoothing, the exports, the original answer a correction is compared with. Teaching all of that a second path for categories was the alternative, about twenty places. One translation at the boundary keeps a single data shape.

**What the worker does for `self`.** Decided once, in `_resolve_run_models` (`workers/detection_worker.py`), which returns the detector to run and the crop classifier, either of which may be absent:

1. The species model's manifest is used as the detector: its weights, its `env`, its `class_mapping`, its `domain`. The image and video detection phases run unchanged. The project's stored detector is not loaded.
2. No `CustomClassificationModel` is built, so the model needs no `inference.py`. `crop_classifier` is `None`, and the existing gates then skip crop classification and the top-5 trim and run the video best-frame pass. Keep the two questions apart: "is there a species model" is `project.classification_model_id` (taxonomy, species selection, track vote), "does something classify crops" is `crop_classifier`. A model that detects by itself has the first and not the second.
3. After the merge, `species_boxes_to_classifications` (`ml/species_detections.py`) rewrites the results file: a class named `person` or `vehicle` keeps its box under that category, every other class becomes an `animal` box with the species as its one classification, at the detector's confidence. A box below the classification gate stays an animal without a species, as with a crop classifier. From here on the file is an ordinary MegaDetector plus classifier result, and taxonomy loading, ingest and postprocessing run as for any species model.

**What the catalog entry needs.** It sits under `cls` with a `region`, `domain` and `taxonomy.csv` like any species model, plus what the detection runtime needs: `boxes_from: "self"` and a `class_mapping` whose names are the labels (lowercase, `person` and `vehicle` for those two). The weights carry `model_type` and `image_size` in their embedded metadata, and the filename has no version token, both for the reasons under "Every detector loads through the megadetector package". Without the metadata the run succeeds with nonsense classes.

**The stored detector on such a project.** `Project.detection_model_id` is never empty and keeps the MegaDetector the form held, greyed out. It is still read for two things, and the answer is right for both because the translated boxes are animal, person and vehicle: the class of a hand-made box (`primary_class`) and the categories the label picker offers. Everything that names the model that ran (the checkpoint meta, the results file, the run readme, the EXIF tags, the recognition file) goes through `box_model_id(project)`, which returns the species model.

**A detector that is not used is not loaded, not required and not shown.** For `full_image` and `self` the worker does not look up or load the stored detector, `GET /projects/{id}/model-readiness` leaves it out (`uses_detector` in `box_source.py`), and the three setup forms show `NoDetectorNotice` in place of the detector picker and do not wait for that detector to be set up (`modelWithoutDetector` in `lib/box-source.ts`). A greyed-out picker was tried first and dropped: it still showed a detector and its "Model details" link, as if that model took part. A full-image run still names the stored detector in its results file, as it always did.

**The older key.** `full_image_cls: true` stays in the catalog on the two full-image models, beside `boxes_from: "full_image"`, because app versions from before `boxes_from` read it. App code reads only `boxes_from`; `ModelManifest` maps the old key to it, and `test_every_species_model_says_where_its_boxes_come_from` keeps the two in step.

**Not built, on purpose.** There is no rule that removes overlapping boxes of different species: MegaDetector has none either, and the megadetector package removes overlaps per class only. There is no per-model default threshold. `scripts/test_models.py` skips a `self` model, since it feeds crops to an `inference.py`.

Pinned by `tests/ml/test_species_detections.py`, `tests/ml/test_box_source.py`, `tests/integration/test_species_detections_ingest.py`, `tests/test_detection_worker_isolation.py`, `tests/api/test_project_model_readiness.py` and `tests/ml/test_catalog_schema.py`.

## Comparing two species models

`POST /api/comparisons` runs two species models on one folder without a project. `workers/compare_worker.py` detects once, classifies a copy of the results per model, and `ml/model_compare.py` compares the two files. The same model on both sides is classified once.

**It is an analysis up to the results file.** The detector, the frame rate, the gate and the rollup come from a `ProjectBase` per side, so from the defaults of a new project. The label steps, the progress context and the warnings are the functions an analysis calls. Smoothing is left out, because it works on the sequences of a stored deployment.

**Nothing is stored but the job row.** The files live in `comparisons/<job id>` in the data folder. A finished comparison stays until the user closes it or starts another one. Cancel and failure remove the folder, and startup removes every folder without a completed job.

**`comparison_dir` accepts only a uuid.** Importing a project package copies its job rows with their ids, and closing a comparison deletes the folder of that id.

**The page finds its state in the job list.** `/compare-models` (`CompareModelsPage.tsx`) asks `comparisonsApi.current` for a running comparison or else the last completed one, so it opens the same after a reload or a restart. If the last run failed, the page says why above the form. A completed job whose result answers 404 was closed. The query does not refetch on focus, because that would take away the window that says why a run failed.

**The progress window has one row per model.** The worker sends the phases `model_a` and `model_b`, and only `model_a` when both sides use the same model. `comparisonRows` in `lib/model-compare.ts` makes the rows from the progress context.

Pinned by `tests/ml/test_model_compare.py`, `tests/test_compare_worker.py`, `tests/api/test_compare.py` and `src/lib/model-compare.test.ts`.

## Creating a custom classification model

To add a new classification model to AddaxAI, create an `inference.py` file in your model's directory that implements the `ModelInference` class.

**Template:** See `/backend/templates/inference_template.py` for a complete template with examples.

**Required interface:**
```python
class ModelInference:
    def __init__(self, model_dir: Path, model_path: Path):
        # Store paths and initialize
        pass

    def check_gpu(self) -> bool:
        # Return True if GPU available
        pass

    def load_model(self) -> None:
        # Load model once at startup
        pass

    def get_crop(self, image: Image.Image, bbox: tuple[float, float, float, float]) -> Image.Image:
        # Crop and preprocess image for your model
        pass

    def get_classification(self, crop: Image.Image) -> list[tuple[str, float]]:
        # Return [(class_name, confidence), ...] for ALL classes
        pass

    def get_class_names(self) -> dict[str, str]:
        # Return {"1": "label1", "2": "label2", ...} (1-indexed)
        pass
```

A model that finds the animals itself (`boxes_from: "self"`) ships no `inference.py`: it runs through the detection runtime. See "Where a species model's boxes come from".

**Benefits of class-based approach:**
- No global variables or `global` keyword needed
- Clear ownership (`self.model`)
- Framework-agnostic (works with PyTorch, Keras, JAX, TensorFlow, etc.)
- IDE autocomplete and type checking work properly

**Examples:**
- NAM-ADS-v1: YOLOv8 (PyTorch) - `/Users/peter/AddaxAI/models/cls/NAM-ADS-v1/inference.py`
- TAS-BB-v1: MEWC-Keras (Keras/JAX) - `/Users/peter/AddaxAI/models/cls/TAS-BB-v1/inference.py`

## Label taxonomy and the hierarchical filter tree

The label filter in the UI can render as either a flat multiselect or a hierarchical tree (class > order > family > genus > species). The tree is built from the `label_taxonomy` table. If no taxonomy rows exist for a project's classification model, the frontend falls back to the flat list.

### Database table: `label_taxonomy`

See `backend/app/models/label_taxonomy.py`.

| Column | Purpose |
|--------|---------|
| `classification_model_id` | Links to the classification model |
| `name` | Display label, **must match `Detection.label`** (this is the join key) |
| `taxon_class` .. `taxon_species` | Formal taxonomy ranks (nullable) |
| `level` | Most specific non-empty rank: `"class"`, `"order"`, `"family"`, `"genus"`, or `"species"` |
| `is_custom` | `True` for user-created entries, `False` for model-sourced entries |

Unique constraint: `(classification_model_id, name)`. All taxonomy functions are idempotent: calling them twice inserts 0 the second time.

`Detection.label` is a plain text field, **not** a foreign key. The tree builder matches it against `label_taxonomy.name` by string equality. This means the `name` value must exactly match whatever string ends up in `Detection.label`.

### How taxonomy gets populated

Taxonomy is populated automatically during two worker phases. All population functions live in `backend/app/ml/taxonomy_db.py`.

#### 1. Custom models with `taxonomy.csv`

Custom classification models (e.g. EUR-DF, NAM-ADS) ship a `taxonomy.csv` alongside their weights:

```csv
model_class,class,order,family,genus,species
leopard,mammalia,carnivora,felidae,panthera,pardus
bird,aves,,,,
```

`populate_taxonomy_from_csv(model_id, csv_path, db)` reads this file and inserts one row per line. The `model_class` column becomes `label_taxonomy.name`. Entries with only partial taxonomy (e.g. "bird" with just `class=aves`) get `level="class"`.

**The file has more columns than the app reads.** After `species` come `variant` (see "The variant rank"), then for some models species names per language (`common_name_fr`, `common_name_nl`), and `taxon_id`. The app reads by column name and ignores the last two kinds. AddaxAI Connect reads them, and writes `taxon_id` to `taxonID` in its Camtrap DP export. What every file has to keep true, because three readers depend on it (the app, Connect, and `docs/scripts/fetch-species.mjs`, which takes the first column by position):

- `model_class` is the first column, and a new column goes after the existing ones.
- UTF-8 without a byte order mark. The app reads with `utf-8`, and a mark makes it skip every row without an error.
- Every row has all its fields, and no field holds a line break.

**`taxon_id` is the Catalogue of Life id of the scientific name the row states**, written as `col:T56G`. Every model has it. `scripts/resolve_taxonomy_gbif.py` writes it for a new model and `scripts/add_taxon_ids.py` adds it to a file that exists, both through `fill_taxon_ids`, and the docstring of `add_taxon_ids.py` holds the rules. The three that matter when reading a file: the name comes from the rank columns and never from `model_class`, only an exact match at GBIF gives an id, and a synonym keeps the id of its own name (the mouflon does not get the id of the sheep). So an empty cell means "no exact match" or "no taxon" (vehicle, empty), not "forgotten". A new version of a model starts without names per language and ids when its file is built from scratch: run `add_taxon_ids.py` on it and copy the names from the previous version by `model_class`.

**Three ids in SpeciesNet's file are written by hand.** `military sand-dragon` (`col:6BMNS`), `australian ibis` (`col:7C9X4`) and `malagasy turtle dove` (`col:477T2`) have a misspelt scientific name that comes from SpeciesNet's own labels file, so the name stays and the lookup finds no exact match. Each carries the id of the correctly spelt species. A run with `--redo` on that file empties them, and a file regenerated from the labels starts without them: put them back by hand.

#### 2. Taxonomic rollup entries

When taxonomic rollup is enabled and a detection's top-1 confidence is below threshold, confidences are summed up the taxonomy tree. If a higher-level taxon (e.g. "felidae" at family level) crosses the threshold, `Detection.label` is set to that taxon name.

**The label is the model's own class when it has one for that taxon.** `load_taxon_class_names` maps every non-variant class to the taxon it *is* (`("family", "aves;galliformes;phasianidae;;")` to `family phasianidae (grouse)`), and `_format_rollup_label` uses that before inventing `genus species` or a bare taxon. This is what the official pipeline does through its `taxonomy_map`, where every ancestor is itself a label (a rollup to aves reads "bird"). Without it a confident "grouse" came back as "phasianidae", WUSA's "fox" as "vulpes", and a sex-age model produced both "odocoileus hemionus (mule deer)" and a rolled-up "odocoileus hemionus": two folders for one deer. Two classes on one chain ("bird" and "raptor" both filed as aves) make the taxon ambiguous, so it falls back to the bare taxon rather than picking one. A model whose species exists only as variants (red fox adult / juvenile, no plain red fox) still gets "vulpes vulpes". Only the label string is affected: which level wins and its confidence are the mechanism's, and stay byte for byte as reverse engineered from `run_md_and_speciesnet`.

`add_rollup_taxonomy_entry(model_id, name, level, taxonomy_lookup, db)` inserts a new `label_taxonomy` row for the rolled-up label so it appears in the tree under the correct branch. Called from `backend/app/ml/postprocessing.py` for each new rolled-up label.

#### 3. Custom taxa list (SpeciesNet)

A project can carry a taxa list (`projects.taxa_mapping`): rows mapping a SpeciesNet taxon (`latin`) to the label the user wants (`label`), read from the file Dan Morris's taxonomy mapping skill makes. Those two keys are AddaxAI's own; only `parse_taxa_list` knows the file's headers (`FORMATS`): `input_latin` / `output_name`, or today's `latin` / `common` / `original_common`, where the label is `original_common` when filled, as in MegaDetector. Rows without a Latin name are skipped, as MegaDetector skips them. The list replaces the country geofence: `update_project` clears `country_code`, `state_code` and `excluded_classes` on every save of a list project, and the form clears them too. The stored list also keeps the file as it was read (`text`), only for the field's Download: users edit their list months later and rarely still have the file, and it travels with packages and backups because it sits on the project row. Labels come from `rows` alone. Everything lives in `backend/app/ml/taxa_mapping.py`.

- **A file loads whole or not at all.** Rows are checked against the model's `taxonomy_release.*.txt`, and a bad file is refused with every bad row listed, the same rows `restrict_to_taxa_list` would refuse. A model without that file cannot take a list.
- **Each list label gets a project-scoped `label_taxonomy` row** at the lowest taxon its rows share ("bird of prey" over a family and an order of birds is Aves). The project's row wins over the model's row of the same name, so a custom "impala" on the genus does not read as SpeciesNet's impala species. Changing or removing the list, switching model or deleting the project drops the rows the list no longer has, and the project's detections on those labels are relinked (`relink_taxa_list_labels`). Verified detections and confirmed observations are left as they are, and a dropped row stays while one of them uses it. Such a row is retired: its `classification_model_id` becomes `retired-taxa-list:<row id>` (`RETIRED` in `taxa_mapping.py`), which takes it out of every lookup by name while the records that point at it by id keep their taxonomy. A list that names the label again takes the row back. Readers that look a model row up by name filter `project_id IS NULL`, or one project's list would shadow the model for every other project.
- **The pipeline order is rollup, list, smoothing**, the order Dan runs them in. The list runs through megadetector's own `restrict_to_taxa_list` (`taxa_mapping_script.py`, ML env), so labels match his runs. If it cannot run, postprocessing fails rather than falling back to SpeciesNet's labels. "human" is protected, so a list without primates does not relabel people.
- **Every run writes the list's rows again** (`apply_taxa_mapping`), after checking the rows against the model's taxonomy file. A project package carries only the rows something uses, so an imported project can hold a list whose labels have no row yet; without the rewrite, its new boxes on those labels would miss the label filter. A model update that dropped a listed taxon fails the run, naming the row.
- **A prediction can stop above every listed taxon** (a jabiru under a birds-of-prey list reads "bird"). `add_taxa_list_ancestor_rows` gives those labels a model row, like the rollup's, so they show in the label filter.

### Where population is triggered

Both workers call `populate_taxonomy_from_csv` when a `taxonomy.csv` exists in the model directory:

| Worker | When | Code location |
|--------|------|---------------|
| `detection_worker.py` | After loading results to DB (phase 6) | ~line 520 |
| `postprocessing_worker.py` | After reprocessing all deployments | ~line 174 |

```python
if taxonomy_csv.exists():
    populate_taxonomy_from_csv(model_id, taxonomy_csv, db)
```

The detection worker runs this once per deployment. The postprocessing worker runs it when reprocessing (e.g. after changing model or settings). Since all functions are idempotent, running them multiple times is safe.

### How the filter tree is built

The filter comes in two parts, because they change at different times (`backend/app/api/crud/label_tree.py`):

- **The tree**, `build_label_filter_tree()`: every label the project has (`present_label_rows`), joined to `label_taxonomy` and nested class > order > family > genus > species. Detector classes (builtin rows: Animal, Person, Fish) are leaves at the root; other labels without ranks go under the "No taxonomy" node. `null` when the project has no labels (the frontend shows a flat list). It changes only when labels change, so it travels in `GET /api/sequences/filter-options` with the names, the colours and the slider limit. That whole request is one pass over the project's boxes.
- **The counts**, `count_labels_under_filters()`: per taxonomy id, what the page would show with that label ticked alone under its other filters, from the page's own count query (`count_by` = `sequence`, `file` or `detection`). `GET /api/sequences/label-counts`. A filter change refetches only this.

The frontend joins them with `withCounts` (`lib/taxonomy-utils.ts`): a leaf the counts leave out reads 0 and cannot be ticked, a parent shows the sum of its leaves. **A count never travels with the tree.** When they did, every filter change and every verify rebuilt the tree too, one extra pass over every box, which on a 2.5M-box project was 12 to 15 s each (2026-11-24).

### The variant rank

Some models predict one level below species (adult vs juvenile fox). Two rules cover the whole feature:

1. **Variant is one more optional rank below species.** One nullable column `label_taxonomy.taxon_variant`, one `level` value `"variant"`, and one extra rung appended to every list that walks ranks: `TAXONOMY_LEVELS` in `taxonomy_db.py`, `_TAXONOMIC_RANK_ORDER` in `separate_folders.py`, `_TAXON_RANK_INDEX` in `similarity_script.py`, the two tree builders, `_taxon_ranks` in `crud/export.py`. If you add a new rank walker, it gets the rung too.
2. **Both display names must be unique per class within a model.** The common name already is (from the label: "Red fox adult"). The variant makes the scientific one unique: `V. vulpes (adult)`, formatted only in `format_scientific_name_from_taxonomy_row`.

The CSV contract: an optional `variant` column in `taxonomy.csv`, lowercase free-form ("adult", "juvenile", "male"), empty means no variant. `species` stays the epithet only. `resolve_taxonomy_gbif.py` passes it through verbatim and never sends it to GBIF.

Consequences that follow from rule 2 and are easy to get wrong:

- **Grouping at species rank must use the binomial built from the rank columns** (`species_binomial` / `species_rank_scientific_sql` in `taxonomic_rank.py`), never the row's own `scientific_name`, which names the leaf and can sit below species. That is what merges adult and juvenile into one species bucket. A merged bucket's common-mode name falls back to the binomial: a variant row has no species-level common name, the same way genus and family buckets read Latin in both modes.
- **"Most specific" needs no change anywhere**: the qualified scientific name is unique, so variants show separately by construction.
- **Camtrap DP never sees a qualified name.** `scientificName` gets the plain binomial; the variant fills `lifeStage` (adult / subadult / juvenile) or `sex` (female / male), else rides in `observationComments` (`_camtrap_variant_fields` in `crud/export.py`).

Two deliberate non-rungs:

- **The rollup does not walk a variant tier** (`TAXONOMY_LEVELS` in `taxonomic_rollup.py` stays at five). Variant values are not taxa; summing "adult" across species would be wrong. Variant siblings share genus and species, so the species-first Path B walk already merges them. Related: rollup sums are keyed by the full ancestor chain, never the bare taxon value, because species epithets repeat across genera (four `canadensis` classes in one real model) and bare-value keys merged them.
- **A taxon every class of which is excluded is not a rollup target, at any rank** (`build_excluded_taxon_keys` in `taxonomic_rollup.py`). Excluding one variant leaves the species backed by its sibling ("red fox juvenile" excluded gives "vulpes vulpes"); excluding every class filed at a taxon, a whole species or an unticked "procyonidae family", sends the rollup past it. That is what the species picker promises, and it only concerns hand edits: the country preset already removes absent taxa through the geofence keys, so the official SpeciesNet walk is unchanged, and genus stays skipped on the excluded path as in that walk.
- **Rank pickers have no "Variant" entry.** "Most specific" already shows variants; a variant rank would duplicate it.

Caveat: sequence smoothing (megadetector upstream) compares classes by their cleaned taxonomy strings, which are identical for variants of one species, so smoothing can reassign labels between variants within a sequence. Measured on a real 16-image run of the first variant model: the "normal" preset changed nothing, the "aggressive" preset rewrote 4 of 16 labels (variants flipped in both directions, and species-level rollup rows propagated down to a variant). That is the same trade smoothing already makes between species, so it is documented, not patched.

Trees stay unchanged for models without variants: species becomes a parent node only when a variant sits below it. `tests/api/test_label_tree.py` and `tests/ml/test_taxonomy_parser.py` pin both shapes.

### The `is_custom` flag

All model-sourced entries (CSV, JSON, rollup) set `is_custom=False`. The flag exists for UI-driven taxonomy creation where users can add custom labels with taxonomy info. Custom entries work identically in the tree builder: it queries all `label_taxonomy` rows for the model regardless of `is_custom`.

### Key files

| File | Purpose |
|------|---------|
| `backend/app/models/label_taxonomy.py` | SQLAlchemy model |
| `backend/app/ml/taxonomy_db.py` | Population functions (CSV, JSON, rollup) |
| `backend/app/ml/taxonomic_rollup.py` | Rollup algorithm (sums confidences up tree) |
| `backend/app/ml/postprocessing.py` | Orchestrates rollup + calls `add_rollup_taxonomy_entry` |
| `backend/app/api/crud/label_tree.py` | The filter tree from `label_taxonomy`, and the counts per label under a page's filters |
| `backend/app/ml/taxonomy_parser.py` | Parses CSV into a tree structure (used for validation, not DB) |
| `backend/tests/ml/test_taxonomy_db.py` | Tests for all population functions |
| `backend/tests/api/test_label_tree.py` | Tests for the tree and its counts |

### Rules

**No ad-hoc database fixes.** Do not run one-time scripts to patch database state. If data is stale or incorrect, fix the code that produces it. The data will be corrected when the user re-runs the relevant operation (analysis, reprocessing, taxonomy population). The app must handle its own data integrity.

**Never overwrite verified detections.** When a user manually verifies or relabels a detection (`Detection.verified == True`), that human judgment takes priority over any machine output. Postprocessing, reprocessing, taxonomic rollup, smoothing, and any other automatic pipeline must skip verified detections. If you are writing code that updates `Detection.label`, `Detection.label_confidence`, or `Detection.category`, always check `verified` first and leave verified records untouched.

This applies to the *reprocessing* path only. A full re-analysis (a folder-run rerun via `POST /api/folder-runs/{id}/rerun`, or re-analysing a deployment) deletes every detection under the parent and rebuilds from the JSON, so verified corrections do not survive it, by design: it is a "start over" operation, not an in-place update. The user-facing docs must not claim corrections survive a re-run of the AI; they survive threshold changes and reprocessing, not re-analysis. See "Deleting analysis data".
**A box without a species always points at its detector class's builtin taxonomy row.** Every class, not only MegaDetector's three: "fish" and "elasmobranch" get a row too. The label filter tree, "Select all" and the colours match on `label_taxonomy_id`, never on label text, so a box with no row is counted in the Detections tab and drawn in the grid but absent from the tree and from every filter that could reach it. That is how a user with 733 such boxes read "no Animal option" (2026-09-06), and how every box of an underwater project went missing (2026-11-19). Two rules keep it:

- **Rows are ensured where a class enters.** `ensure_builtin_labels(db, categories)` creates the row of any class it is given (name the class, level `none`, both display names `builtin_display_name`, the capitalised class). The ingest ensures the run's own `detection_categories`, phase 7 the deployment's classes, and every request that clears a label the classes of the boxes at hand. Startup seeds only animal, person and vehicle, so the label picker offers them before anything was analysed.
- **`clear_classification` in `ml/taxonomy_db.py` is the one writer for "no species"**: the ingest, the phase 7 update and its exclusion sweep, a drawn box without a label, a PATCH or bulk relabel that empties a label, deleting a custom label and an undo back to no species. It raises on a class with no row rather than leave a box no filter can find.

Databases from before 2026-11-19 are repaired by migration `a8b2c4d6e8f0`, which also covers older project packages, since import upgrades a package before reading it. With the rule holding, the "else the category" fallbacks for unlabelled boxes are gone. The `label` fallbacks stay: a classifier without `taxonomy.csv` leaves labelled boxes with no row. Pinned by `tests/api/test_detector_class_labels.py`, the fish case in `tests/integration/test_images_only_pipeline.py` and the migration's tests in `tests/db/test_migration_data.py`.

**The server decides the class of a hand-made box.** A box drawn by hand, a species added by hand on the Counts page, and a person or vehicle box relabelled to a species take the detector's `primary_class` from the catalog (`app/ml/primary_class.py`): "animal" for a MegaDetector, "fish" for the Community Fish Detector, "elasmobranch" for SharkTrack. A species keeps a wildlife box's own class. The frontend sends a category only when the person picked a detector class (Person, Fish), and the server ignores one sent beside a species, which old saved hotkeys still do. It used to send a hard-coded "animal", which put an "Animal" leaf, chart bar and Summary row into fish projects. `category_after_human_edit` is the whole rule. A class-only count row is stored as an AI row of that class is (`label = category`, the class's builtin row), so it merges with the AI row and survives a MaxN rebuild.

**Counts per class use the class's own name.** The deployment and site info sheets and the dashboard's Files tile report `ClassCounts`: `{"classes": {"fish": 17, "elasmobranch": 1}, "empty": 0}`, largest first, classes with nothing left out. They used to be three fixed fields, animal, person and vehicle, which filed every shark under "animal" and showed "Person 0, Vehicle 0" on projects whose detector knows neither. The sheets count individuals (`count_individuals_by_class` in `crud/sequence_observation.py`, one helper for both), the tile counts files by `observation_type`. One frontend component, `ObservationCategoriesSection`, draws the sheet rows. The label picker's detector classes (`GET /api/projects/{id}/categories`) are the detector's manifest `classes` plus the classes the project's sequences already count, so a project whose detector was changed, or one opened where its detector is not installed, can still set a box back to its own class.

**A track card without a species leaves each box on its own class.** The tracker does not keep classes apart: a track of a deer can pick up a vehicle box behind it. `apply_card_labels` copies a card's species to every box of its track, but a card with no species points each box at the builtin row of the box's own class, one UPDATE per class, so the vehicle box stays a "Vehicle" in the label filter. Pinned by `test_a_card_without_a_species_leaves_each_box_on_its_own_class`.

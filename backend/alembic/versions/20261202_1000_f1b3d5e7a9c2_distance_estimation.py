"""distance_reference on deployments, distance_m on detections

Distance estimation (future-plans/depth-estimation.md). A deployment holds
its reference frame, reference points and fit report as one JSON value; a
box holds its distance from the camera in metres. Both are nullable: NULL
means no reference points and no distance yet, so no existing row needs a
value and no row is touched.

Guarded against drifted beta DBs (DEVELOPERS.md): add and drop are each
skipped when the live schema is already in the target state.

Revision ID: f1b3d5e7a9c2
Revises: e0a2c4e6f8b2
Create Date: 2026-12-02 10:00:00

"""
from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "f1b3d5e7a9c2"
down_revision: str | None = "e0a2c4e6f8b2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_COLUMNS = (
    ("deployments", "distance_reference", sa.JSON()),
    ("detections", "distance_m", sa.Float()),
)


def _columns(bind: sa.engine.Connection, table: str) -> set[str]:
    return {c["name"] for c in sa.inspect(bind).get_columns(table)}


def upgrade() -> None:
    bind = op.get_bind()
    for table, column, column_type in _COLUMNS:
        if column not in _columns(bind, table):
            op.add_column(table, sa.Column(column, column_type, nullable=True))


def downgrade() -> None:
    bind = op.get_bind()
    for table, column, _ in _COLUMNS:
        if column in _columns(bind, table):
            op.execute(f"ALTER TABLE {table} DROP COLUMN {column}")

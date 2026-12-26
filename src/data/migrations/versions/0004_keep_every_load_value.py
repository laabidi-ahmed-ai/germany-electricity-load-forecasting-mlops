"""Keep every value SMARD publishes for the load, not only the latest one.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-25

SMARD changes its load values twice: the newest hours within about a day, and a whole month
about ten weeks after it ends (docs/engineering-log.md §15). ``load_actual`` has one value per
hour, so a new value replaced the one that the forecasts and the live scores had used.

Upgrade, in Alembic's transaction. On Postgres ``load_actual`` is first locked against writes;
reads still work. The new table ``load_actual_revision`` then starts as a copy of it (any
row-count difference aborts). The copy is a snapshot of the values held at the upgrade: its
``ingested_at`` is when each row was last written (every ingest rewrites the hours it
re-reads), not when the value was first seen, and earlier values were never kept. The history
is complete only from the upgrade onward.

SQLite does not undo a failed migration: copy a local file first, and go back to the copy
if the upgrade fails (docs/operations.md, "Schema migrations"). A second try on the same file
stops with "table already exists". That is on purpose: the upgrade never drops a
``load_actual_revision``, because it could hold a real history.

The dashboard role can read the new table through the default privileges it was given with
0003; the runbook checks it (docs/operations.md, "Keep every load value (0004)").

Downgrade to 0003 drops the new table, and with it, for good, every earlier value recorded
since the upgrade: ``load_actual`` still has only the latest. So a downgrade is for a code
problem right after the deploy; later, fix forward.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.engine import Connection

# revision identifiers, used by Alembic.
revision: str = "0004"
down_revision: str | Sequence[str] | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

log = logging.getLogger("alembic.runtime.migration")

SEED = sa.text(
    "INSERT INTO load_actual_revision (timestamp_utc, source, load_mw, ingested_at)"
    " SELECT timestamp_utc, source, load_mw, ingested_at FROM load_actual"
)


def _utc(name: str) -> sa.Column:
    return sa.Column(name, sa.DateTime(timezone=True), nullable=False, primary_key=True)


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        # A lock that cannot be had soon aborts the run instead of making every writer wait.
        bind.execute(sa.text("SET LOCAL lock_timeout = '30s'"))
        bind.execute(sa.text("LOCK TABLE load_actual IN EXCLUSIVE MODE"))
    op.create_table(
        "load_actual_revision",
        _utc("timestamp_utc"),
        sa.Column("source", sa.String(16), nullable=False, primary_key=True),
        sa.Column("load_mw", sa.Float(), nullable=False),
        _utc("ingested_at"),
    )
    rows = count_rows(bind, "load_actual")
    inserted = bind.execute(SEED).rowcount
    copied = count_rows(bind, "load_actual_revision")
    if not rows == inserted == copied:
        raise RuntimeError(
            f"load_actual: {rows} rows, {inserted} inserted, {copied} in load_actual_revision "
            "- aborted"
        )
    log.info("load_actual_revision: seeded with %d rows", rows)


def downgrade() -> None:
    op.drop_table("load_actual_revision")


def count_rows(conn: Connection, table: str) -> int:
    return int(conn.execute(sa.text(f"SELECT count(*) FROM {table}")).scalar_one())

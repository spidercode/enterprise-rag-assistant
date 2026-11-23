"""add document content hash

Revision ID: 2dee28626bf0
Revises: e3d041dc346f
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "2dee28626bf0"
down_revision: Union[str, Sequence[str], None] = "e3d041dc346f"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. Add the column as nullable for safe backfilling.
    op.add_column(
        "documents",
        sa.Column("content_hash", sa.String(length=64), nullable=True),
    )

    # 2. Backfill the existing document with its actual SHA-256 hash.
    connection = op.get_bind()

    result = connection.execute(
        sa.text(
            """
            UPDATE documents
            SET content_hash = :content_hash
            WHERE id = 24
            """
        ),
        {
            "content_hash": (
                "3c053dbffefe7e52bcd5f11ac847e099522e41d7623f3490dafd5dabbb554ebd"
            )
        },
    )

    if result.rowcount != 1:
        raise RuntimeError("Expected to backfill exactly one existing document.")

    # 3. Ensure every existing document has a hash.
    op.alter_column(
        "documents",
        "content_hash",
        existing_type=sa.String(length=64),
        nullable=False,
    )

    # 4. Enforce uniqueness at database level.
    op.create_index(
        "ix_documents_content_hash",
        "documents",
        ["content_hash"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_documents_content_hash",
        table_name="documents",
    )

    op.drop_column("documents", "content_hash")

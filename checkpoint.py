
import sqlite3
from config import CHECKPOINT_DIR


DB_PATH = CHECKPOINT_DIR / "ingestion.db"


def get_connection():
    return sqlite3.connect(DB_PATH)


def initialize_database():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                document_id TEXT PRIMARY KEY,
                document_name TEXT,
                file_path TEXT,
                file_hash TEXT UNIQUE,
                total_pages INTEGER DEFAULT 0,
                status TEXT DEFAULT 'pending',
                error_message TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS batches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id TEXT,
                batch_number INTEGER,
                status TEXT DEFAULT 'pending',
                completed_chunks INTEGER DEFAULT 0,
                error_message TEXT,
                FOREIGN KEY(document_id)
                    REFERENCES documents(document_id),
                UNIQUE(document_id, batch_number)
            )
        """)


def register_document(
    document_id,
    document_name,
    file_path,
    file_hash,
    total_pages
):

    with get_connection() as conn:

        conn.execute("""
            INSERT INTO documents (
                document_id,
                document_name,
                file_path,
                file_hash,
                total_pages,
                status
            )
            VALUES (?, ?, ?, ?, ?, 'pending')
            ON CONFLICT(document_id) DO UPDATE SET
                document_name = excluded.document_name,
                file_path = excluded.file_path,
                total_pages = excluded.total_pages
        """, (
            document_id,
            document_name,
            file_path,
            file_hash,
            total_pages
        ))


def update_document_status(document_id, status, error=None):

    with get_connection() as conn:

        conn.execute("""
            UPDATE documents
            SET status = ?, error_message = ?
            WHERE document_id = ?
        """, (status, error, document_id))


def register_batch(document_id, batch_number):

    with get_connection() as conn:

        conn.execute("""
            INSERT OR IGNORE INTO batches (
                document_id,
                batch_number,
                status
            )
            VALUES (?, ?, 'pending')
        """, (document_id, batch_number))


def update_batch_status(
    document_id,
    batch_number,
    status,
    completed_chunks=0,
    error=None
):

    with get_connection() as conn:

        conn.execute("""
            UPDATE batches
            SET status = ?,
                completed_chunks = ?,
                error_message = ?
            WHERE document_id = ? AND batch_number = ?
        """, (
            status,
            completed_chunks,
            error,
            document_id,
            batch_number
        ))


def get_pending_batches(document_id):

    with get_connection() as conn:

        cursor = conn.execute("""
            SELECT batch_number
            FROM batches
            WHERE document_id = ? AND status != 'completed'
            ORDER BY batch_number
        """, (document_id,))

        return [row[0] for row in cursor.fetchall()]


def delete_document_records(document_id):
    """
    Delete SQLite checkpoint records for one PDF.
    """

    with get_connection() as conn:

        conn.execute(
            "DELETE FROM batches WHERE document_id = ?",
            (document_id,)
        )

        conn.execute(
            "DELETE FROM documents WHERE document_id = ?",
            (document_id,)
        )

    print(f"Checkpoint records deleted for: {document_id}")
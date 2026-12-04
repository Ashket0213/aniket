# backend/database.py
"""
SQLite database setup, backward-compatible migrations, and connection helpers
for LawBot 2.0 (Document Intelligence + Dynamic Lawyer Connect).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "lawbot.db"

VERIFICATION_STATUSES = (
    "Pending Verification",
    "Verified",
    "Rejected",
    "Needs Reverification",
)

CONSULTATION_STATUSES = (
    "Pending",
    "Accepted",
    "Rejected",
    "Completed",
    "Cancelled",
)


def get_db() -> sqlite3.Connection:
    """Get a database connection with row factory and foreign keys enabled."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {row["name"] for row in rows}


def _ensure_column(
    conn: sqlite3.Connection,
    table_name: str,
    column_name: str,
    column_def: str,
) -> None:
    if column_name not in _table_columns(conn, table_name):
        conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_def}")


def _migrate_lawyers_table(conn: sqlite3.Connection) -> None:
    """Add Phase 3 verification, provenance, and structured profile columns safely."""
    migrations = [
        ("designation", "TEXT NOT NULL DEFAULT 'Advocate'"),
        ("practice_areas", "TEXT NOT NULL DEFAULT ''"),
        ("city", "TEXT NOT NULL DEFAULT ''"),
        ("state", "TEXT NOT NULL DEFAULT ''"),
        ("law_firm", "TEXT NOT NULL DEFAULT ''"),
        ("qualifications", "TEXT NOT NULL DEFAULT ''"),
        ("consultation_modes", "TEXT NOT NULL DEFAULT ''"),
        ("public_contact", "TEXT NOT NULL DEFAULT ''"),
        ("profile_url", "TEXT NOT NULL DEFAULT ''"),
        ("data_source", "TEXT NOT NULL DEFAULT 'legacy_seed'"),
        ("verification_status", "TEXT NOT NULL DEFAULT 'Pending Verification'"),
        ("verification_date", "TEXT"),
        ("verified_by", "TEXT"),
        ("last_updated", "TEXT"),
        ("consultation_fee", "TEXT"),
        ("photo_url", "TEXT"),
        ("is_verified_experience", "INTEGER NOT NULL DEFAULT 0"),
        ("availability_notes", "TEXT NOT NULL DEFAULT ''"),
        ("source_provenance_json", "TEXT NOT NULL DEFAULT '{}'"),
        ("conflict_flags_json", "TEXT NOT NULL DEFAULT '[]'"),
    ]
    for col, col_def in migrations:
        _ensure_column(conn, "lawyers", col, col_def)

    # Populate city/state/practice_areas/public_contact from legacy columns only where empty
    rows = conn.execute(
        "SELECT id, specialization, location, contact, data_source, verification_status, "
        "city, state, practice_areas, public_contact FROM lawyers"
    ).fetchall()
    for row in rows:
        updates: dict[str, object] = {}
        if not row["practice_areas"] and row["specialization"]:
            updates["practice_areas"] = row["specialization"]
        if not row["city"] and row["location"]:
            parts = [p.strip() for p in str(row["location"]).split(",") if p.strip()]
            if parts:
                updates["city"] = parts[0]
            if len(parts) > 1:
                updates["state"] = parts[1]
        if not row["public_contact"] and row["contact"]:
            updates["public_contact"] = row["contact"]
        if not row["verification_status"]:
            updates["verification_status"] = "Pending Verification"
        if updates:
            set_clause = ", ".join(f"{k} = ?" for k in updates)
            conn.execute(
                f"UPDATE lawyers SET {set_clause} WHERE id = ?",
                (*updates.values(), row["id"]),
            )


def _migrate_consultations_table(conn: sqlite3.Connection) -> None:
    """Add case summary, consent, mode, and status tracking columns safely."""
    migrations = [
        ("consultation_mode", "TEXT NOT NULL DEFAULT ''"),
        ("case_summary_json", "TEXT NOT NULL DEFAULT '{}'"),
        ("consent_given", "INTEGER NOT NULL DEFAULT 0"),
        ("consent_timestamp", "TEXT"),
        ("user_email", "TEXT NOT NULL DEFAULT ''"),
        ("user_phone", "TEXT NOT NULL DEFAULT ''"),
        ("urgency", "TEXT NOT NULL DEFAULT 'Normal'"),
        ("admin_notes", "TEXT NOT NULL DEFAULT ''"),
        ("updated_at", "TEXT"),
        ("duplicate_hash", "TEXT NOT NULL DEFAULT ''"),
    ]
    for col, col_def in migrations:
        _ensure_column(conn, "consultation_requests", col, col_def)


def init_db() -> None:
    """Create tables and apply backward-compatible migrations without dropping existing data."""
    conn = get_db()
    cursor = conn.cursor()

    # Core lawyers table (preserves existing schema + extended columns)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS lawyers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            specialization TEXT NOT NULL,
            location TEXT NOT NULL,
            languages TEXT NOT NULL,
            experience_years INTEGER NOT NULL DEFAULT 0,
            profile TEXT NOT NULL DEFAULT '',
            contact TEXT NOT NULL DEFAULT '',
            availability TEXT NOT NULL DEFAULT 'Not specified'
        )
    """)

    # Consultation requests table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS consultation_requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            legal_issue TEXT NOT NULL,
            preferred_language TEXT,
            preferred_date TEXT,
            contact_info TEXT NOT NULL,
            description TEXT,
            lawyer_id INTEGER,
            status TEXT NOT NULL DEFAULT 'Pending',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (lawyer_id) REFERENCES lawyers(id)
        )
    """)

    # Document analysis sessions (no raw binary files stored)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS document_analyses (
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            file_type TEXT NOT NULL,
            file_size_bytes INTEGER NOT NULL,
            page_count INTEGER NOT NULL,
            ocr_used INTEGER NOT NULL DEFAULT 0,
            ocr_pages_json TEXT NOT NULL DEFAULT '[]',
            warnings_json TEXT NOT NULL DEFAULT '[]',
            summary_json TEXT NOT NULL DEFAULT '{}',
            clauses_json TEXT NOT NULL DEFAULT '[]',
            risks_json TEXT NOT NULL DEFAULT '[]',
            chunks_json TEXT NOT NULL DEFAULT '[]',
            pages_json TEXT NOT NULL DEFAULT '[]',
            llm_used INTEGER NOT NULL DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Document-specific conversation history
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS document_chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            citations_json TEXT NOT NULL DEFAULT '[]',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (document_id) REFERENCES document_analyses(id) ON DELETE CASCADE
        )
    """)

    # External lawyer source registry
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS lawyer_sources (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_name TEXT NOT NULL UNIQUE,
            source_type TEXT NOT NULL,
            base_url TEXT NOT NULL,
            api_available INTEGER NOT NULL DEFAULT 0,
            terms_checked INTEGER NOT NULL DEFAULT 1,
            robots_allowed INTEGER NOT NULL DEFAULT 0,
            attribution TEXT NOT NULL DEFAULT '',
            access_notes TEXT NOT NULL DEFAULT '',
            last_inspected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_synced_at TIMESTAMP,
            status TEXT NOT NULL DEFAULT 'inspected'
        )
    """)

    # Verification audit log
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS lawyer_verification_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lawyer_id INTEGER NOT NULL,
            previous_status TEXT,
            new_status TEXT NOT NULL,
            changed_by TEXT NOT NULL,
            reason TEXT NOT NULL DEFAULT '',
            source_url TEXT NOT NULL DEFAULT '',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (lawyer_id) REFERENCES lawyers(id) ON DELETE CASCADE
        )
    """)

    # Explicit maintained lawyer availability slots
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS lawyer_availability (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lawyer_id INTEGER NOT NULL,
            day_of_week TEXT NOT NULL,
            start_time TEXT NOT NULL,
            end_time TEXT NOT NULL,
            timezone TEXT NOT NULL DEFAULT 'IST',
            consultation_mode TEXT NOT NULL DEFAULT 'Video',
            is_active INTEGER NOT NULL DEFAULT 1,
            notes TEXT NOT NULL DEFAULT '',
            FOREIGN KEY (lawyer_id) REFERENCES lawyers(id) ON DELETE CASCADE
        )
    """)

    # Consultation notification audit trail
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS consultation_notifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            consultation_id INTEGER NOT NULL,
            channel TEXT NOT NULL,
            recipient TEXT NOT NULL,
            payload_json TEXT NOT NULL DEFAULT '{}',
            delivery_status TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (consultation_id) REFERENCES consultation_requests(id) ON DELETE CASCADE
        )
    """)

    _migrate_lawyers_table(conn)
    _migrate_consultations_table(conn)

    conn.commit()
    conn.close()


def dict_from_row(row: sqlite3.Row) -> dict:
    """Convert a sqlite3.Row to a plain dict."""
    return dict(row)

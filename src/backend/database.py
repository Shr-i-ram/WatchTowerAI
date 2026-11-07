"""
Persistent Incident Database Module (SQLite)

Manages persistent storage for suspicious-object incidents, allowing incidents
to survive application restarts, support rich querying/filtering in the web
dashboard, and maintain synchronization with local incident files.
"""

import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.incident.config import INCIDENTS_DIR, PROJECT_ROOT

logger = logging.getLogger(__name__)

DB_PATH = PROJECT_ROOT / "data" / "cctv_monitoring.db"


class IncidentDatabase:
    """Manages the SQLite database for CCTV monitoring incidents."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self.sync_existing_incident_files()

    def _get_connection(self) -> sqlite3.Connection:
        """Create a new SQLite connection with foreign keys and dict-like rows."""
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        """Create the incidents table and indices if they do not exist, and migrate columns."""
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    incident_id TEXT PRIMARY KEY,
                    camera_id TEXT NOT NULL DEFAULT 'CAM-01',
                    incident_type TEXT NOT NULL DEFAULT 'OBJECT_SUSPICION',
                    start_time TEXT NOT NULL,
                    end_time TEXT,
                    duration_seconds REAL DEFAULT 0.0,
                    suspicious_objects TEXT NOT NULL,       -- JSON array
                    object_confidences TEXT DEFAULT '{}',   -- JSON object
                    recognized_people TEXT DEFAULT '[]',    -- JSON array
                    has_unknown_person INTEGER DEFAULT 0,
                    action_at_event TEXT DEFAULT 'Walk',
                    reason TEXT,
                    evidence_video_path TEXT,
                    report_path TEXT,
                    summary_text TEXT,
                    email_status TEXT DEFAULT 'NOT_ATTEMPTED', -- SENT, FAILED, LOCAL_ONLY, EXCEEDED_LIMIT
                    status TEXT DEFAULT 'CONFIRMED',           -- CONFIRMED, REVIEWED, DISMISSED
                    created_at TEXT NOT NULL,
                    input_source TEXT DEFAULT 'webcam',
                    video_filename TEXT,
                    video_time_start TEXT,
                    video_time_end TEXT,
                    video_duration REAL,
                    session_id TEXT
                );
                """
            )
            # Safe migration for existing databases created before video support
            cur = conn.execute("PRAGMA table_info(incidents);")
            existing_cols = {row["name"] for row in cur.fetchall()}
            migrations = [
                ("input_source", "TEXT DEFAULT 'webcam'"),
                ("video_filename", "TEXT"),
                ("video_time_start", "TEXT"),
                ("video_time_end", "TEXT"),
                ("video_duration", "REAL"),
                ("session_id", "TEXT"),
            ]
            for col_name, col_type in migrations:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE incidents ADD COLUMN {col_name} {col_type};")
                    logger.info(f"[DB] Migrated incidents table: added column {col_name}")

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_incidents_start_time ON incidents(start_time DESC);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_incidents_status ON incidents(status);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_incidents_type ON incidents(incident_type);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_incidents_input_source ON incidents(input_source);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_incidents_session_id ON incidents(session_id);"
            )
            conn.commit()
            logger.info(f"[DB] Initialized incident database at {self.db_path}")

    def insert_incident(
        self,
        incident_id: str,
        start_time: str,
        end_time: Optional[str],
        duration_seconds: float,
        suspicious_objects: List[str],
        object_confidences: Dict[str, float],
        recognized_people: List[str],
        has_unknown_person: bool,
        action_at_event: str = "Walk",
        reason: Optional[str] = None,
        evidence_video_path: Optional[str] = None,
        report_path: Optional[str] = None,
        summary_text: Optional[str] = None,
        email_status: str = "LOCAL_ONLY",
        status: str = "CONFIRMED",
        camera_id: str = "CAM-01",
        created_at: Optional[str] = None,
        input_source: str = "webcam",
        video_filename: Optional[str] = None,
        video_time_start: Optional[str] = None,
        video_time_end: Optional[str] = None,
        video_duration: Optional[float] = None,
        session_id: Optional[str] = None,
    ) -> bool:
        """Insert a new incident into the database."""
        now_str = created_at or datetime.now().isoformat()
        if not reason:
            objs = ", ".join(suspicious_objects) if suspicious_objects else "suspicious item"
            reason = (
                f"The incident was created because the object detection pipeline identified {objs} "
                f"and the detection remained confirmed for the configured temporal confirmation period."
            )

        with self._get_connection() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO incidents (
                        incident_id, camera_id, incident_type, start_time, end_time,
                        duration_seconds, suspicious_objects, object_confidences,
                        recognized_people, has_unknown_person, action_at_event,
                        reason, evidence_video_path, report_path, summary_text,
                        email_status, status, created_at, input_source, video_filename,
                        video_time_start, video_time_end, video_duration, session_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(incident_id) DO UPDATE SET
                        end_time = excluded.end_time,
                        duration_seconds = excluded.duration_seconds,
                        suspicious_objects = excluded.suspicious_objects,
                        object_confidences = excluded.object_confidences,
                        recognized_people = excluded.recognized_people,
                        has_unknown_person = excluded.has_unknown_person,
                        action_at_event = excluded.action_at_event,
                        reason = excluded.reason,
                        evidence_video_path = COALESCE(excluded.evidence_video_path, incidents.evidence_video_path),
                        report_path = COALESCE(excluded.report_path, incidents.report_path),
                        summary_text = COALESCE(excluded.summary_text, incidents.summary_text),
                        email_status = excluded.email_status,
                        status = excluded.status,
                        input_source = COALESCE(excluded.input_source, incidents.input_source),
                        video_filename = COALESCE(excluded.video_filename, incidents.video_filename),
                        video_time_start = COALESCE(excluded.video_time_start, incidents.video_time_start),
                        video_time_end = COALESCE(excluded.video_time_end, incidents.video_time_end),
                        video_duration = COALESCE(excluded.video_duration, incidents.video_duration),
                        session_id = COALESCE(excluded.session_id, incidents.session_id);
                    """,
                    (
                        incident_id,
                        camera_id,
                        "OBJECT_SUSPICION",
                        start_time,
                        end_time,
                        duration_seconds,
                        json.dumps(suspicious_objects),
                        json.dumps(object_confidences),
                        json.dumps(recognized_people),
                        1 if has_unknown_person else 0,
                        action_at_event,
                        reason,
                        evidence_video_path,
                        report_path,
                        summary_text,
                        email_status,
                        status,
                        now_str,
                        input_source,
                        video_filename,
                        video_time_start,
                        video_time_end,
                        video_duration,
                        session_id,
                    ),
                )
                conn.commit()
                logger.info(f"[DB] Stored incident record {incident_id} (source={input_source})")
                return True
            except Exception as e:
                logger.error(f"[DB] Error inserting incident {incident_id}: {e}")
                return False

    def get_incident(self, incident_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a single incident by ID."""
        with self._get_connection() as conn:
            cur = conn.execute("SELECT * FROM incidents WHERE incident_id = ?", (incident_id,))
            row = cur.fetchone()
            if row:
                return self._row_to_dict(row)
        return None

    def get_incidents(
        self,
        search: Optional[str] = None,
        object_filter: Optional[str] = None,
        person_filter: Optional[str] = None,
        status_filter: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        input_source_filter: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """
        Query incidents with optional search, filters, pagination.
        Returns (list_of_incidents, total_count).
        """
        query_clauses = ["1=1"]
        params: List[Any] = []

        if search:
            query_clauses.append(
                "(incident_id LIKE ? OR suspicious_objects LIKE ? OR recognized_people LIKE ? OR summary_text LIKE ? OR video_filename LIKE ?)"
            )
            s_param = f"%{search.strip()}%"
            params.extend([s_param, s_param, s_param, s_param, s_param])

        if object_filter:
            query_clauses.append("suspicious_objects LIKE ?")
            params.append(f'%"{object_filter.strip()}"%')

        if person_filter:
            query_clauses.append("recognized_people LIKE ?")
            params.append(f'%"{person_filter.strip()}"%')

        if status_filter:
            query_clauses.append("status = ?")
            params.append(status_filter.strip().upper())

        if input_source_filter and input_source_filter.strip().lower() not in ("all", ""):
            query_clauses.append("input_source = ?")
            params.append(input_source_filter.strip().lower())

        if date_from:
            query_clauses.append("start_time >= ?")
            params.append(date_from)

        if date_to:
            query_clauses.append("start_time <= ?")
            params.append(date_to)

        where_str = " AND ".join(query_clauses)

        with self._get_connection() as conn:
            # Count total matching
            count_cur = conn.execute(f"SELECT COUNT(*) as total FROM incidents WHERE {where_str}", params)
            total = count_cur.fetchone()["total"]

            # Fetch rows
            fetch_query = f"""
                SELECT * FROM incidents
                WHERE {where_str}
                ORDER BY start_time DESC
                LIMIT ? OFFSET ?
            """
            cur = conn.execute(fetch_query, params + [limit, offset])
            rows = cur.fetchall()
            incidents = [self._row_to_dict(r) for r in rows]

            return incidents, total

    def update_incident_status(self, incident_id: str, new_status: str) -> bool:
        """Update incident status (e.g. REVIEWED, DISMISSED, CONFIRMED)."""
        with self._get_connection() as conn:
            cur = conn.execute(
                "UPDATE incidents SET status = ? WHERE incident_id = ?",
                (new_status.upper(), incident_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def update_incident_email_status(self, incident_id: str, email_status: str) -> bool:
        """Update incident email delivery status (e.g. SENT, FAILED, LOCAL_ONLY, PENDING)."""
        with self._get_connection() as conn:
            cur = conn.execute(
                "UPDATE incidents SET email_status = ? WHERE incident_id = ?",
                (email_status.upper(), incident_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def get_stats(self) -> Dict[str, Any]:
        """Return aggregate statistics for dashboard summary."""
        today_prefix = datetime.now().strftime("%Y-%m-%d")
        with self._get_connection() as conn:
            total_cur = conn.execute("SELECT COUNT(*) as c FROM incidents")
            total = total_cur.fetchone()["c"]

            today_cur = conn.execute(
                "SELECT COUNT(*) as c FROM incidents WHERE start_time LIKE ?",
                (f"{today_prefix}%",),
            )
            today_count = today_cur.fetchone()["c"]

            evidence_cur = conn.execute(
                "SELECT COUNT(*) as c FROM incidents WHERE evidence_video_path IS NOT NULL AND evidence_video_path != ''"
            )
            evidence_count = evidence_cur.fetchone()["c"]

            status_cur = conn.execute(
                "SELECT status, COUNT(*) as c FROM incidents GROUP BY status"
            )
            status_counts = {r["status"]: r["c"] for r in status_cur.fetchall()}

            return {
                "total_incidents": total,
                "today_incidents": today_count,
                "evidence_count": evidence_count,
                "status_counts": status_counts,
            }

    def sync_existing_incident_files(self, incidents_dir: Path = INCIDENTS_DIR) -> int:
        """
        Scan incidents_dir for any existing .json report files and insert them into
        the database if they aren't already present.
        """
        if not incidents_dir.exists():
            return 0

        synced = 0
        json_files = list(incidents_dir.glob("*.json"))
        for jf in json_files:
            try:
                with open(jf, "r", encoding="utf-8") as f:
                    data = json.load(f)

                incident_id = data.get("event_id")
                if not incident_id:
                    continue

                # Check if exists
                if self.get_incident(incident_id) is not None:
                    continue

                # Check associated mp4 video
                mp4_path = data.get("video_clip_path")
                if not mp4_path or not Path(mp4_path).exists():
                    candidate_mp4 = incidents_dir / f"{incident_id}.mp4"
                    if candidate_mp4.exists():
                        mp4_path = str(candidate_mp4)

                suspicious_labels = data.get("suspicious_labels", [])
                label_confidences = data.get("label_confidences", {})
                observed_identities = data.get("observed_identities", [])
                has_unknown = data.get("has_unknown_person", False)

                self.insert_incident(
                    incident_id=incident_id,
                    start_time=data.get("start_time", datetime.now().isoformat()),
                    end_time=data.get("end_time"),
                    duration_seconds=data.get("duration_seconds", 0.0),
                    suspicious_objects=suspicious_labels,
                    object_confidences=label_confidences,
                    recognized_people=observed_identities,
                    has_unknown_person=has_unknown,
                    action_at_event="Standing",
                    reason=None,
                    evidence_video_path=mp4_path,
                    report_path=str(jf),
                    summary_text=data.get("summary_text"),
                    email_status="LOCAL_ONLY",
                    status="CONFIRMED",
                    created_at=data.get("start_time"),
                    input_source=data.get("input_source", "webcam"),
                    video_filename=data.get("video_filename"),
                    video_time_start=data.get("video_time_start"),
                    video_time_end=data.get("video_time_end"),
                    video_duration=data.get("video_duration"),
                    session_id=data.get("session_id"),
                )
                synced += 1
            except Exception as e:
                logger.warning(f"[DB] Could not sync incident file {jf}: {e}")

        if synced > 0:
            logger.info(f"[DB] Synced {synced} historical incidents from {incidents_dir}")
        return synced

    def _row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        """Convert a SQLite Row into a rich dictionary with parsed JSON fields."""
        d = dict(row)
        for json_col in ("suspicious_objects", "object_confidences", "recognized_people"):
            if d.get(json_col):
                try:
                    d[json_col] = json.loads(d[json_col])
                except Exception:
                    pass
        d["has_unknown_person"] = bool(d.get("has_unknown_person", 0))
        d["evidence_available"] = bool(
            d.get("evidence_video_path") and Path(d["evidence_video_path"]).exists()
        )
        d["input_source"] = d.get("input_source") or "webcam"
        return d


# Global database instance
db = IncidentDatabase()

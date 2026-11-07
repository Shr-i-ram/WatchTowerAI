"""
Incident Management Routes Module

Provides REST endpoints for querying the persistent incident database,
fetching detailed incident reports, filtering by threat object/person,
and updating resolution status.
"""

from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from src.backend.database import db

router = APIRouter(prefix="/api/incidents", tags=["Incidents"])


class StatusUpdateRequest(BaseModel):
    status: str  # CONFIRMED, REVIEWED, DISMISSED


@router.get("")
def list_incidents(
    search: Optional[str] = Query(None, description="Search ID, objects, people, summary"),
    object: Optional[str] = Query(None, description="Filter by suspicious object label"),
    person: Optional[str] = Query(None, description="Filter by recognized person name"),
    status: Optional[str] = Query(None, description="Filter by status (CONFIRMED, REVIEWED, DISMISSED)"),
    date_from: Optional[str] = Query(None, description="Start date ISO string"),
    date_to: Optional[str] = Query(None, description="End date ISO string"),
    input_source: Optional[str] = Query(None, description="Filter by input source (all, webcam, uploaded_video)"),
    page: int = Query(1, ge=1, description="Page number (1-indexed)"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
):
    """List historical incidents with multi-field search, filtering, and pagination."""
    offset = (page - 1) * page_size
    incidents, total = db.get_incidents(
        search=search,
        object_filter=object,
        person_filter=person,
        status_filter=status,
        date_from=date_from,
        date_to=date_to,
        input_source_filter=input_source,
        limit=page_size,
        offset=offset,
    )
    total_pages = (total + page_size - 1) // page_size if total > 0 else 1
    return {
        "items": incidents,
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
    }


@router.get("/stats")
def get_incident_stats():
    """Retrieve aggregate statistics for dashboard summary cards."""
    return db.get_stats()


@router.get("/{incident_id}")
def get_incident_detail(incident_id: str):
    """Retrieve full incident record and metadata."""
    incident = db.get_incident(incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return incident


@router.patch("/{incident_id}/status")
def update_status(incident_id: str, body: StatusUpdateRequest):
    """Update incident review/resolution status."""
    valid_statuses = {"CONFIRMED", "REVIEWED", "DISMISSED"}
    status_upper = body.status.strip().upper()
    if status_upper not in valid_statuses:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid status '{body.status}'. Must be one of {sorted(valid_statuses)}",
        )
    success = db.update_incident_status(incident_id, status_upper)
    if not success:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return {"incident_id": incident_id, "status": status_upper, "updated": True}

"""
Application tracking routes — CRUD for job applications.
"""

import logging
from datetime import date, datetime, timedelta, timezone
from typing import Optional

from pydantic import BaseModel, Field
from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import select, desc

from api.deps import DbSession, CurrentUser
from db.models import Application, ApplicationStatus

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/applications", tags=["Applications"])


# ── Schemas ──────────────────────────────────────────────────────────────

class ApplicationCreate(BaseModel):
    company: str = Field(..., min_length=1, max_length=255)
    role: str = Field(..., min_length=1, max_length=255)
    status: str = Field(default="applied")
    applied_at: Optional[date] = None
    notes: Optional[str] = None
    recruiter_contact: Optional[str] = None


class ApplicationUpdate(BaseModel):
    status: Optional[str] = None
    notes: Optional[str] = None
    recruiter_contact: Optional[str] = None


class ApplicationResponse(BaseModel):
    id: str
    company: str
    role: str
    status: str
    applied_at: str
    last_updated: str
    notes: str | None
    recruiter_contact: str | None
    days_since_update: int

    model_config = {"from_attributes": True}


# ── Routes ───────────────────────────────────────────────────────────────

@router.get("", response_model=list[ApplicationResponse])
async def list_applications(
    current_user: CurrentUser,
    db: DbSession,
    status_filter: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
):
    """List all tracked job applications."""
    query = select(Application).where(Application.user_id == current_user.id)

    if status_filter:
        try:
            s = ApplicationStatus(status_filter)
            query = query.where(Application.status == s)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid status. Valid: {[s.value for s in ApplicationStatus]}",
            )

    query = query.order_by(desc(Application.applied_at)).limit(limit)
    result = await db.execute(query)
    apps = result.scalars().all()

    now = datetime.now(timezone.utc)
    return [
        ApplicationResponse(
            id=a.id,
            company=a.company,
            role=a.role,
            status=a.status.value if hasattr(a.status, 'value') else str(a.status),
            applied_at=a.applied_at.isoformat() if a.applied_at else "",
            last_updated=a.last_updated.isoformat() if a.last_updated else "",
            notes=a.notes,
            recruiter_contact=a.recruiter_contact,
            days_since_update=(now - a.last_updated).days if a.last_updated else 0,
        )
        for a in apps
    ]


@router.post("", response_model=ApplicationResponse, status_code=201)
async def create_application(
    request: ApplicationCreate,
    current_user: CurrentUser,
    db: DbSession,
):
    """Manually add a job application."""
    try:
        status_enum = ApplicationStatus(request.status)
    except ValueError:
        status_enum = ApplicationStatus.APPLIED

    app = Application(
        user_id=current_user.id,
        company=request.company,
        role=request.role,
        status=status_enum,
        applied_at=request.applied_at or date.today(),
        notes=request.notes,
        recruiter_contact=request.recruiter_contact,
    )
    db.add(app)
    await db.flush()

    logger.info(f"User {current_user.id} added application: {request.company} - {request.role}")

    return ApplicationResponse(
        id=app.id,
        company=app.company,
        role=app.role,
        status=app.status.value,
        applied_at=app.applied_at.isoformat(),
        last_updated=app.last_updated.isoformat() if app.last_updated else "",
        notes=app.notes,
        recruiter_contact=app.recruiter_contact,
        days_since_update=0,
    )


@router.put("/{app_id}", response_model=ApplicationResponse)
async def update_application(
    app_id: str,
    request: ApplicationUpdate,
    current_user: CurrentUser,
    db: DbSession,
):
    """Update application status or notes."""
    result = await db.execute(
        select(Application).where(
            Application.id == app_id,
            Application.user_id == current_user.id,
        )
    )
    app = result.scalar_one_or_none()
    if not app:
        raise HTTPException(status_code=404, detail="Application not found")

    if request.status:
        try:
            app.status = ApplicationStatus(request.status)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid status")

    if request.notes is not None:
        app.notes = request.notes
    if request.recruiter_contact is not None:
        app.recruiter_contact = request.recruiter_contact

    await db.flush()

    now = datetime.now(timezone.utc)
    return ApplicationResponse(
        id=app.id,
        company=app.company,
        role=app.role,
        status=app.status.value,
        applied_at=app.applied_at.isoformat(),
        last_updated=app.last_updated.isoformat() if app.last_updated else "",
        notes=app.notes,
        recruiter_contact=app.recruiter_contact,
        days_since_update=(now - app.last_updated).days if app.last_updated else 0,
    )


@router.delete("/{app_id}")
async def delete_application(
    app_id: str,
    current_user: CurrentUser,
    db: DbSession,
):
    """Delete a tracked application."""
    result = await db.execute(
        select(Application).where(
            Application.id == app_id,
            Application.user_id == current_user.id,
        )
    )
    app = result.scalar_one_or_none()
    if not app:
        raise HTTPException(status_code=404, detail="Application not found")

    await db.delete(app)
    return {"message": "Application deleted", "id": app_id}


@router.get("/stale", response_model=list[ApplicationResponse])
async def stale_applications(
    current_user: CurrentUser,
    db: DbSession,
    days: int = Query(default=10, ge=1, le=90),
):
    """
    Get applications with no status update in the specified number of days.
    Default: 10 days — "Which companies haven't replied in 10 days?"
    """
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)

    result = await db.execute(
        select(Application)
        .where(
            Application.user_id == current_user.id,
            Application.last_updated < cutoff,
            Application.status.in_([
                ApplicationStatus.APPLIED,
                ApplicationStatus.SCREENING,
            ]),
        )
        .order_by(Application.applied_at)
    )
    apps = result.scalars().all()

    now = datetime.now(timezone.utc)
    return [
        ApplicationResponse(
            id=a.id,
            company=a.company,
            role=a.role,
            status=a.status.value,
            applied_at=a.applied_at.isoformat(),
            last_updated=a.last_updated.isoformat() if a.last_updated else "",
            notes=a.notes,
            recruiter_contact=a.recruiter_contact,
            days_since_update=(now - a.last_updated).days if a.last_updated else 0,
        )
        for a in apps
    ]

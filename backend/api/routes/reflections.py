"""
Reflection routes — weekly reflection summaries and progress tracking.
"""

import logging
from datetime import date, timedelta
from typing import Optional

from pydantic import BaseModel
from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from sqlalchemy import select, desc

from api.deps import DbSession, CurrentUser
from db.models import Reflection, Episode

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/reflections", tags=["Reflections"])


# ── Schemas ──────────────────────────────────────────────────────────────

class ReflectionResponse(BaseModel):
    id: str
    week_start: str
    week_end: str
    summary: dict
    importance_score: float
    created_at: str

    model_config = {"from_attributes": True}


class ProgressData(BaseModel):
    total_episodes: int
    topics_studied: list[str]
    avg_confidence: float
    study_streak_days: int
    weak_areas_addressed: int


# ── Background Tasks ─────────────────────────────────────────────────────

async def _generate_reflection_bg(user_id: str):
    """Background task to generate weekly reflection."""
    from db.session import async_session_factory
    from memory.reflection.reflection_engine import ReflectionEngine

    engine = ReflectionEngine()

    async with async_session_factory() as db:
        try:
            reflection = await engine.generate_weekly_reflection(user_id, db)
            await db.commit()
            logger.info(f"Weekly reflection generated for user {user_id}: {reflection.id}")
        except Exception as e:
            logger.error(f"Reflection generation failed for user {user_id}: {e}")
            await db.rollback()


# ── Routes ───────────────────────────────────────────────────────────────

@router.get("", response_model=list[ReflectionResponse])
async def list_reflections(
    current_user: CurrentUser,
    db: DbSession,
    limit: int = Query(default=10, ge=1, le=50),
):
    """List weekly reflections, most recent first."""
    result = await db.execute(
        select(Reflection)
        .where(Reflection.user_id == current_user.id)
        .order_by(desc(Reflection.week_start))
        .limit(limit)
    )
    reflections = result.scalars().all()

    return [
        ReflectionResponse(
            id=r.id,
            week_start=r.week_start.isoformat(),
            week_end=r.week_end.isoformat(),
            summary=r.summary,
            importance_score=r.importance_score,
            created_at=r.created_at.isoformat() if r.created_at else "",
        )
        for r in reflections
    ]


@router.get("/latest", response_model=Optional[ReflectionResponse])
async def latest_reflection(current_user: CurrentUser, db: DbSession):
    """Get the most recent weekly reflection."""
    result = await db.execute(
        select(Reflection)
        .where(Reflection.user_id == current_user.id)
        .order_by(desc(Reflection.week_start))
        .limit(1)
    )
    r = result.scalar_one_or_none()

    if not r:
        return None

    return ReflectionResponse(
        id=r.id,
        week_start=r.week_start.isoformat(),
        week_end=r.week_end.isoformat(),
        summary=r.summary,
        importance_score=r.importance_score,
        created_at=r.created_at.isoformat() if r.created_at else "",
    )


@router.post("/generate")
async def trigger_reflection(
    current_user: CurrentUser,
    background_tasks: BackgroundTasks,
):
    """Manually trigger weekly reflection generation."""
    background_tasks.add_task(_generate_reflection_bg, current_user.id)

    return {
        "message": "Reflection generation started in background",
        "user_id": current_user.id,
    }


@router.get("/progress", response_model=ProgressData)
async def get_progress(
    current_user: CurrentUser,
    db: DbSession,
    days: int = Query(default=7, ge=1, le=90),
):
    """Get learning progress data for the specified period."""
    from datetime import date as date_type
    from sqlalchemy import func, distinct

    cutoff = date_type.today() - timedelta(days=days)

    # Get episodes in period
    result = await db.execute(
        select(Episode)
        .where(
            Episode.user_id == current_user.id,
            Episode.date >= cutoff,
        )
    )
    episodes = result.scalars().all()

    # Calculate metrics
    topics = list(set(e.topic for e in episodes))
    avg_confidence = (
        sum(e.confidence for e in episodes) / len(episodes)
        if episodes else 0.0
    )

    # Study streak: consecutive days with at least one episode
    study_dates = sorted(set(e.date for e in episodes), reverse=True)
    streak = 0
    current = date.today()
    for d in study_dates:
        if d == current or d == current - timedelta(days=1):
            streak += 1
            current = d
        else:
            break

    # Count how many weak areas were addressed
    user_weak_areas = (current_user.profile or {}).get("weak_areas", [])
    addressed = sum(
        1 for area in user_weak_areas
        if any(area.lower() in t.lower() for t in topics)
    )

    return ProgressData(
        total_episodes=len(episodes),
        topics_studied=topics,
        avg_confidence=round(avg_confidence, 2),
        study_streak_days=streak,
        weak_areas_addressed=addressed,
    )

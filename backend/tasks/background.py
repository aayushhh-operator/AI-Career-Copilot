"""
Background task scheduler for AI Career Copilot.
Replaces Celery+Redis with asyncio-based scheduling for local dev.

Tasks:
- Weekly reflection generation (every Sunday at midnight)
- Nightly memory decay/cleanup (every night at 2 AM)
- Stale application check (daily at 9 AM)
"""

import asyncio
import logging
from datetime import datetime, timezone, time, timedelta

logger = logging.getLogger(__name__)

# Global reference to running tasks
_scheduler_tasks: list[asyncio.Task] = []


async def _run_at_interval(
    name: str,
    func,
    interval_hours: float,
    initial_delay_hours: float = 0,
):
    """Run a function at a fixed interval."""
    if initial_delay_hours > 0:
        await asyncio.sleep(initial_delay_hours * 3600)

    while True:
        try:
            logger.info(f"⏰ Running scheduled task: {name}")
            await func()
            logger.info(f"✅ Scheduled task completed: {name}")
        except Exception as e:
            logger.error(f"❌ Scheduled task failed: {name} — {e}")

        await asyncio.sleep(interval_hours * 3600)


async def _weekly_reflection_task():
    """Generate weekly reflections for all active users."""
    from db.session import async_session_factory
    from db.models import User
    from memory.reflection.reflection_engine import ReflectionEngine
    from sqlalchemy import select

    engine = ReflectionEngine()

    async with async_session_factory() as db:
        result = await db.execute(
            select(User).where(User.is_onboarded == True)
        )
        users = result.scalars().all()

        for user in users:
            try:
                await engine.generate_weekly_reflection(user.id, db)
                await db.commit()
                logger.info(f"Weekly reflection generated for user {user.id}")
            except Exception as e:
                logger.error(f"Reflection failed for user {user.id}: {e}")
                await db.rollback()


async def _nightly_decay_task():
    """Run memory decay for all users."""
    from db.session import async_session_factory
    from memory.scoring.decay_engine import DecayEngine

    decay = DecayEngine()

    async with async_session_factory() as db:
        try:
            await decay.run_decay(db)
            await db.commit()
            logger.info("Nightly memory decay completed")
        except Exception as e:
            logger.error(f"Memory decay failed: {e}")
            await db.rollback()


async def _stale_apps_task():
    """Check for stale applications and log warnings."""
    from db.session import async_session_factory
    from db.models import Application, ApplicationStatus
    from sqlalchemy import select
    from datetime import date

    async with async_session_factory() as db:
        cutoff = datetime.now(timezone.utc) - timedelta(days=10)
        result = await db.execute(
            select(Application)
            .where(
                Application.last_updated < cutoff,
                Application.status.in_([
                    ApplicationStatus.APPLIED,
                    ApplicationStatus.SCREENING,
                ]),
            )
        )
        stale = result.scalars().all()
        if stale:
            logger.info(
                f"Found {len(stale)} stale applications: "
                + ", ".join(f"{a.company} ({a.role})" for a in stale)
            )


async def start_scheduler():
    """Start all background scheduled tasks."""
    global _scheduler_tasks

    # Weekly reflection — run every 168 hours (7 days), with 1 hour initial delay
    task1 = asyncio.create_task(
        _run_at_interval("Weekly Reflection", _weekly_reflection_task, 168, 1)
    )
    _scheduler_tasks.append(task1)

    # Nightly decay — run every 24 hours, with 0.5 hour initial delay
    task2 = asyncio.create_task(
        _run_at_interval("Memory Decay", _nightly_decay_task, 24, 0.5)
    )
    _scheduler_tasks.append(task2)

    # Stale app check — run every 24 hours, with 0.25 hour initial delay
    task3 = asyncio.create_task(
        _run_at_interval("Stale App Check", _stale_apps_task, 24, 0.25)
    )
    _scheduler_tasks.append(task3)

    logger.info(f"Scheduled {len(_scheduler_tasks)} background tasks")


async def stop_scheduler():
    """Cancel all scheduled tasks."""
    for task in _scheduler_tasks:
        task.cancel()
    _scheduler_tasks.clear()

"""
Memory management routes — CRUD for user memories, stats, visualization data.
"""

import logging
from typing import Optional

from pydantic import BaseModel, Field
from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import select, func, desc, and_

from api.deps import DbSession, CurrentUser
from db.models import Memory, MemoryType, FactType

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/memories", tags=["Memories"])


# ── Schemas ──────────────────────────────────────────────────────────────

class MemoryResponse(BaseModel):
    id: str
    memory_type: str
    fact_type: str | None
    content: str
    importance_score: float
    confidence: float
    decay_factor: float
    is_superseded: bool
    metadata_json: dict | None
    created_at: str
    last_accessed_at: str

    model_config = {"from_attributes": True}


class MemoryStats(BaseModel):
    total_memories: int
    by_type: dict[str, int]
    avg_importance: float
    superseded_count: int
    high_importance_count: int  # > 0.7
    decaying_count: int  # importance < 0.3


class MemoryConfirmRequest(BaseModel):
    confirmed: bool
    corrected_content: Optional[str] = None


# ── Routes ───────────────────────────────────────────────────────────────

@router.get("", response_model=list[MemoryResponse])
async def list_memories(
    current_user: CurrentUser,
    db: DbSession,
    memory_type: Optional[str] = Query(default=None),
    min_importance: float = Query(default=0.0, ge=0.0, le=1.0),
    max_importance: float = Query(default=1.0, ge=0.0, le=1.0),
    include_superseded: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    """
    List user's memories with filtering options.
    Great for the memory visualization dashboard.
    """
    query = select(Memory).where(Memory.user_id == current_user.id)

    if not include_superseded:
        query = query.where(Memory.is_superseded == False)

    if memory_type:
        try:
            mt = MemoryType(memory_type)
            query = query.where(Memory.memory_type == mt)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid memory type. Valid: {[t.value for t in MemoryType]}",
            )

    query = query.where(
        and_(
            Memory.importance_score >= min_importance,
            Memory.importance_score <= max_importance,
        )
    )

    query = query.order_by(desc(Memory.importance_score)).limit(limit).offset(offset)

    result = await db.execute(query)
    memories = result.scalars().all()

    return [
        MemoryResponse(
            id=m.id,
            memory_type=m.memory_type.value if hasattr(m.memory_type, 'value') else str(m.memory_type),
            fact_type=m.fact_type.value if m.fact_type and hasattr(m.fact_type, 'value') else None,
            content=m.content,
            importance_score=m.importance_score,
            confidence=m.confidence,
            decay_factor=m.decay_factor,
            is_superseded=m.is_superseded,
            metadata_json=m.metadata_json,
            created_at=m.created_at.isoformat() if m.created_at else "",
            last_accessed_at=m.last_accessed_at.isoformat() if m.last_accessed_at else "",
        )
        for m in memories
    ]


@router.get("/stats", response_model=MemoryStats)
async def memory_stats(current_user: CurrentUser, db: DbSession):
    """Get aggregate statistics about user's memories."""
    base = select(Memory).where(Memory.user_id == current_user.id)

    # Total count
    total_result = await db.execute(
        select(func.count()).select_from(
            base.where(Memory.is_superseded == False).subquery()
        )
    )
    total = total_result.scalar() or 0

    # Count by type
    type_result = await db.execute(
        select(Memory.memory_type, func.count())
        .where(Memory.user_id == current_user.id, Memory.is_superseded == False)
        .group_by(Memory.memory_type)
    )
    by_type = {row[0].value if hasattr(row[0], 'value') else str(row[0]): row[1] for row in type_result}

    # Average importance
    avg_result = await db.execute(
        select(func.avg(Memory.importance_score))
        .where(Memory.user_id == current_user.id, Memory.is_superseded == False)
    )
    avg_importance = round(avg_result.scalar() or 0.0, 3)

    # Superseded count
    sup_result = await db.execute(
        select(func.count())
        .where(Memory.user_id == current_user.id, Memory.is_superseded == True)
    )
    superseded = sup_result.scalar() or 0

    # High importance (> 0.7)
    high_result = await db.execute(
        select(func.count())
        .where(
            Memory.user_id == current_user.id,
            Memory.is_superseded == False,
            Memory.importance_score > 0.7,
        )
    )
    high_count = high_result.scalar() or 0

    # Decaying (< 0.3)
    decay_result = await db.execute(
        select(func.count())
        .where(
            Memory.user_id == current_user.id,
            Memory.is_superseded == False,
            Memory.importance_score < 0.3,
        )
    )
    decay_count = decay_result.scalar() or 0

    return MemoryStats(
        total_memories=total,
        by_type=by_type,
        avg_importance=avg_importance,
        superseded_count=superseded,
        high_importance_count=high_count,
        decaying_count=decay_count,
    )


@router.delete("/{memory_id}")
async def delete_memory(
    memory_id: str,
    current_user: CurrentUser,
    db: DbSession,
):
    """Delete a specific memory. Users can curate their memory store."""
    result = await db.execute(
        select(Memory).where(
            Memory.id == memory_id,
            Memory.user_id == current_user.id,
        )
    )
    memory = result.scalar_one_or_none()
    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found")

    await db.delete(memory)
    logger.info(f"User {current_user.id} deleted memory {memory_id}")

    return {"message": "Memory deleted", "id": memory_id}


@router.put("/{memory_id}/confirm")
async def confirm_memory(
    memory_id: str,
    request: MemoryConfirmRequest,
    current_user: CurrentUser,
    db: DbSession,
):
    """
    User confirms or rejects an extracted memory.
    Confirmed memories get boosted importance and never decay.
    Rejected memories are superseded.
    """
    result = await db.execute(
        select(Memory).where(
            Memory.id == memory_id,
            Memory.user_id == current_user.id,
        )
    )
    memory = result.scalar_one_or_none()
    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found")

    if request.confirmed:
        memory.confidence = 1.0
        memory.decay_factor = 0.0  # Never decay user-confirmed memories
        memory.importance_score = max(memory.importance_score, 0.8)
        if request.corrected_content:
            memory.content = request.corrected_content
        memory.metadata_json = {**(memory.metadata_json or {}), "user_confirmed": True}
        message = "Memory confirmed and protected from decay"
    else:
        memory.is_superseded = True
        memory.metadata_json = {**(memory.metadata_json or {}), "user_rejected": True}
        message = "Memory rejected and archived"

    logger.info(
        f"User {current_user.id} {'confirmed' if request.confirmed else 'rejected'} memory {memory_id}"
    )

    return {"message": message, "id": memory_id}

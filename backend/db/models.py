"""
SQLAlchemy ORM models for AI Career Copilot.

Uses SQLAlchemy 2.0 declarative style with Mapped types.
pgvector Vector column for embedding storage with HNSW index.
"""

import enum
import uuid
from datetime import datetime, date
from typing import Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    String, Text, Float, Integer, Boolean, DateTime, Date,
    ForeignKey, Index, Enum, func, JSON
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import (
    DeclarativeBase, Mapped, mapped_column, relationship
)


class Base(DeclarativeBase):
    """Base class for all ORM models."""
    pass


# ── Enums ────────────────────────────────────────────────────────────────

class MemoryType(str, enum.Enum):
    SEMANTIC = "semantic"       # Factual: "User likes backend engineering"
    EPISODIC = "episodic"       # Event: "User struggled with Kafka on May 20"
    PREFERENCE = "preference"   # Style: "Prefers concise explanations"
    REFLECTION = "reflection"   # Summary: "Avoids system design consistently"


class ApplicationStatus(str, enum.Enum):
    APPLIED = "applied"
    SCREENING = "screening"
    INTERVIEW = "interview"
    OFFER = "offer"
    REJECTED = "rejected"
    WITHDRAWN = "withdrawn"


class FactType(str, enum.Enum):
    SKILL = "skill"
    WEAKNESS = "weakness"
    GOAL = "goal"
    PREFERENCE = "preference"
    INTEREST = "interest"
    EXPERIENCE = "experience"


# ── Models ───────────────────────────────────────────────────────────────

class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    hashed_password: Mapped[str] = mapped_column(String(255))
    full_name: Mapped[str] = mapped_column(String(255))
    
    # JSONB profile stores onboarding data:
    # {target_role, preferred_stack, weak_areas, dream_companies, 
    #  study_time, learning_goals, explanation_style}
    profile: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    
    is_onboarded: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    # Relationships
    memories: Mapped[list["Memory"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    episodes: Mapped[list["Episode"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    applications: Mapped[list["Application"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    reflections: Mapped[list["Reflection"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    chat_sessions: Mapped[list["ChatSession"]] = relationship(back_populates="user", cascade="all, delete-orphan")


class Memory(Base):
    """
    Core memory unit. Stores semantic facts, episodic events, preferences, 
    and reflections with their vector embeddings for similarity search.
    """
    __tablename__ = "memories"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    
    memory_type: Mapped[MemoryType] = mapped_column(Enum(MemoryType))
    fact_type: Mapped[Optional[FactType]] = mapped_column(Enum(FactType), nullable=True)
    content: Mapped[str] = mapped_column(Text)
    
    # Importance and decay
    importance_score: Mapped[float] = mapped_column(Float, default=0.5)
    confidence: Mapped[float] = mapped_column(Float, default=0.8)
    decay_factor: Mapped[float] = mapped_column(Float, default=1.0)  # 0 = never decay
    
    # Vector embedding (1536 dims for text-embedding-3-small)
    embedding = mapped_column(Vector(1536), nullable=True)
    
    # Metadata
    metadata_json: Mapped[Optional[dict]] = mapped_column(JSON, default=dict)
    source_session_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    
    # Lifecycle
    is_superseded: Mapped[bool] = mapped_column(Boolean, default=False)
    superseded_by: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    last_accessed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    
    # Relationship
    user: Mapped["User"] = relationship(back_populates="memories")

    __table_args__ = (
        Index("ix_memories_user_type", "user_id", "memory_type"),
        Index("ix_memories_importance", "user_id", "importance_score"),
        Index(
            "ix_memories_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )


class Episode(Base):
    """
    Study/learning episode tracking.
    Records what the user studied, confidence level, and difficulty.
    """
    __tablename__ = "episodes"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    
    topic: Mapped[str] = mapped_column(String(500))
    category: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    date: Mapped[date] = mapped_column(Date, default=date.today)
    confidence: Mapped[float] = mapped_column(Float, default=0.5)  # 0-1
    difficulty: Mapped[str] = mapped_column(String(50), default="medium")  # easy/medium/hard
    session_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    
    user: Mapped["User"] = relationship(back_populates="episodes")

    __table_args__ = (
        Index("ix_episodes_user_date", "user_id", "date"),
        Index("ix_episodes_user_topic", "user_id", "topic"),
    )


class Application(Base):
    """Job application tracking."""
    __tablename__ = "applications"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    
    company: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(255))
    status: Mapped[ApplicationStatus] = mapped_column(
        Enum(ApplicationStatus), default=ApplicationStatus.APPLIED
    )
    applied_at: Mapped[date] = mapped_column(Date, default=date.today)
    last_updated: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    recruiter_contact: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    
    user: Mapped["User"] = relationship(back_populates="applications")


class Reflection(Base):
    """
    Weekly reflection summaries generated by the reflection engine.
    Higher-level memories that compress and summarize weekly activity.
    """
    __tablename__ = "reflections"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    
    week_start: Mapped[date] = mapped_column(Date)
    week_end: Mapped[date] = mapped_column(Date)
    
    # JSONB summary structure:
    # {improvements: [], weak_areas: [], topics_covered: [], 
    #  study_hours: float, confidence_trend: str, recommendations: []}
    summary: Mapped[dict] = mapped_column(JSON, default=dict)
    
    importance_score: Mapped[float] = mapped_column(Float, default=0.9)
    
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    
    user: Mapped["User"] = relationship(back_populates="reflections")

    __table_args__ = (
        Index("ix_reflections_user_week", "user_id", "week_start"),
    )


class ChatSession(Base):
    """Chat session storage for conversation history."""
    __tablename__ = "chat_sessions"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    
    title: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    
    # Messages stored as JSONB array:
    # [{"role": "user"|"assistant", "content": "...", "timestamp": "..."}]
    messages: Mapped[list] = mapped_column(JSON, default=list)
    
    # Hash for idempotent memory extraction
    conversation_hash: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, index=True
    )
    
    # Which memories were used in responses
    memories_used: Mapped[Optional[list]] = mapped_column(JSON, default=list)
    
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
    
    user: Mapped["User"] = relationship(back_populates="chat_sessions")


class ResponseLog(Base):
    """
    Logs which memories were injected for each response.
    Enables explainability: "This response was based on..."
    """
    __tablename__ = "response_logs"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[str] = mapped_column(String(36), index=True)
    session_id: Mapped[str] = mapped_column(String(36), index=True)
    
    query: Mapped[str] = mapped_column(Text)
    response_preview: Mapped[str] = mapped_column(Text)  # first 500 chars
    
    # Memory IDs and scores that were injected
    memories_injected: Mapped[list] = mapped_column(JSON, default=list)
    
    # Novelty tracking — avoid repetitive responses
    response_hash: Mapped[str] = mapped_column(String(64), index=True)
    
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

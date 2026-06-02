"""
Onboarding routes — user profile setup and initial memory seeding.
"""

import logging
from pydantic import BaseModel, Field
from fastapi import APIRouter, BackgroundTasks
from sqlalchemy import select

from api.deps import DbSession, CurrentUser
from db.models import User, Memory, MemoryType, FactType

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/onboarding", tags=["Onboarding"])


# ── Schemas ──────────────────────────────────────────────────────────────

class OnboardingRequest(BaseModel):
    target_role: str = Field(..., description="e.g., Backend Engineer, ML Engineer")
    preferred_stack: list[str] = Field(..., description="e.g., [FastAPI, Kafka, PostgreSQL]")
    weak_areas: list[str] = Field(..., description="e.g., [System Design, DSA]")
    dream_companies: list[str] = Field(..., description="e.g., [JPMorgan, Atlassian]")
    study_time_hours: float = Field(..., ge=0.5, le=16, description="Hours per day")
    learning_goals: list[str] = Field(default=[], description="Specific goals")
    explanation_style: str = Field(
        default="concise",
        description="concise | detailed | examples-heavy"
    )


class OnboardingResponse(BaseModel):
    message: str
    memories_created: int
    graph_nodes_created: int


# ── Background Tasks ─────────────────────────────────────────────────────

async def _seed_memories_and_graph(user_id: str, profile: dict):
    """
    Background task: Extract semantic memories from onboarding profile
    and seed the Neo4j knowledge graph.
    """
    from db.session import async_session_factory
    from llm.embeddings import EmbeddingClient
    from graph.graph_updater import GraphUpdater

    embed_client = EmbeddingClient()
    graph_updater = GraphUpdater()

    async with async_session_factory() as db:
        try:
            # Generate semantic memories from profile
            memory_statements = []

            # Target role
            memory_statements.append({
                "content": f"User's target role is {profile['target_role']}",
                "fact_type": FactType.GOAL,
                "importance": 0.95,
            })

            # Tech stack
            for tech in profile.get("preferred_stack", []):
                memory_statements.append({
                    "content": f"User is proficient in or prefers {tech}",
                    "fact_type": FactType.SKILL,
                    "importance": 0.8,
                })

            # Weak areas
            for area in profile.get("weak_areas", []):
                memory_statements.append({
                    "content": f"User identifies {area} as a weak area that needs improvement",
                    "fact_type": FactType.WEAKNESS,
                    "importance": 0.9,
                })

            # Dream companies
            for company in profile.get("dream_companies", []):
                memory_statements.append({
                    "content": f"User is targeting {company} for employment",
                    "fact_type": FactType.GOAL,
                    "importance": 0.85,
                })

            # Learning goals
            for goal in profile.get("learning_goals", []):
                memory_statements.append({
                    "content": f"User's learning goal: {goal}",
                    "fact_type": FactType.GOAL,
                    "importance": 0.8,
                })

            # Style preference
            memory_statements.append({
                "content": f"User prefers {profile.get('explanation_style', 'concise')} explanations",
                "fact_type": FactType.PREFERENCE,
                "importance": 0.7,
            })

            # Store memories with embeddings
            texts = [m["content"] for m in memory_statements]
            embeddings = await embed_client.embed_batch(texts)

            for mem_data, embedding in zip(memory_statements, embeddings):
                memory = Memory(
                    user_id=user_id,
                    memory_type=MemoryType.SEMANTIC,
                    fact_type=mem_data["fact_type"],
                    content=mem_data["content"],
                    importance_score=mem_data["importance"],
                    confidence=1.0,  # User-provided = max confidence
                    decay_factor=0.0,  # Onboarding memories never decay
                    embedding=embedding,
                    metadata_json={"source": "onboarding"},
                )
                db.add(memory)

            await db.commit()
            logger.info(
                f"Created {len(memory_statements)} onboarding memories for user {user_id}"
            )

            # Seed Neo4j knowledge graph
            try:
                await graph_updater.update_from_onboarding(user_id, profile)
                logger.info(f"Seeded knowledge graph for user {user_id}")
            except Exception as e:
                logger.warning(f"Graph seeding failed (Neo4j may not be running): {e}")

        except Exception as e:
            logger.error(f"Error seeding memories for user {user_id}: {e}")
            await db.rollback()


# ── Routes ───────────────────────────────────────────────────────────────

@router.post("/profile", response_model=OnboardingResponse)
async def complete_onboarding(
    request: OnboardingRequest,
    current_user: CurrentUser,
    db: DbSession,
    background_tasks: BackgroundTasks,
):
    """
    Complete user onboarding. Stores profile data and triggers
    background memory extraction + knowledge graph seeding.
    """
    # Build profile dict
    profile = {
        "target_role": request.target_role,
        "preferred_stack": request.preferred_stack,
        "weak_areas": request.weak_areas,
        "dream_companies": request.dream_companies,
        "study_time_hours": request.study_time_hours,
        "learning_goals": request.learning_goals,
        "explanation_style": request.explanation_style,
    }

    # Update user profile
    current_user.profile = profile
    current_user.is_onboarded = True
    await db.flush()

    # Calculate expected counts
    memories_count = (
        1  # target role
        + len(request.preferred_stack)
        + len(request.weak_areas)
        + len(request.dream_companies)
        + len(request.learning_goals)
        + 1  # style preference
    )

    graph_nodes_count = (
        1  # user node
        + len(request.preferred_stack)  # skill nodes
        + len(request.weak_areas)  # topic/skill nodes
        + len(request.dream_companies)  # company nodes
    )

    # Trigger background memory seeding
    background_tasks.add_task(_seed_memories_and_graph, current_user.id, profile)

    logger.info(f"Onboarding completed for user {current_user.email}")

    return OnboardingResponse(
        message="Onboarding complete! Your AI career coach is being personalized.",
        memories_created=memories_count,
        graph_nodes_created=graph_nodes_count,
    )


@router.get("/status")
async def onboarding_status(current_user: CurrentUser):
    """Check if user has completed onboarding."""
    return {
        "is_onboarded": current_user.is_onboarded,
        "profile": current_user.profile,
    }

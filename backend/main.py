"""
AI Career Copilot — FastAPI Application Entry Point

A persistent AI companion that learns, adapts, and evolves with the user
through a multi-layer memory architecture.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from core.config import settings

# Configure logging
logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    Initializes DB, Neo4j, and background scheduler on startup.
    Cleans up resources on shutdown.
    """
    logger.info("🚀 Starting AI Career Copilot...")

    # Initialize PostgreSQL + pgvector
    try:
        from db.session import init_db
        await init_db()
        logger.info("✅ PostgreSQL + pgvector initialized")
    except Exception as e:
        logger.error(f"❌ Database initialization failed: {e}")
        logger.warning("   Make sure PostgreSQL is running and the database exists")

    # Initialize Neo4j
    try:
        from db.graph import init_graph
        await init_graph()
        logger.info("✅ Neo4j graph database initialized")
    except Exception as e:
        logger.warning(f"⚠️  Neo4j initialization failed (optional): {e}")
        logger.warning("   The app will work without Neo4j, but graph features will be disabled")

    # Start background task scheduler
    try:
        from tasks.background import start_scheduler
        await start_scheduler()
        logger.info("✅ Background task scheduler started")
    except Exception as e:
        logger.warning(f"⚠️  Scheduler startup failed: {e}")

    logger.info("🎯 AI Career Copilot is ready!")
    logger.info(f"   API docs: http://localhost:8000/docs")
    logger.info(f"   Frontend: {settings.cors_origins}")

    yield

    # Shutdown
    logger.info("🛑 Shutting down AI Career Copilot...")

    try:
        from db.session import close_db
        await close_db()
        logger.info("✅ Database connections closed")
    except Exception:
        pass

    try:
        from db.graph import close_graph
        await close_graph()
        logger.info("✅ Neo4j connection closed")
    except Exception:
        pass

    logger.info("👋 Goodbye!")


# Create FastAPI app
app = FastAPI(
    title=settings.app_name,
    description=(
        "An AI assistant that helps students and job seekers through "
        "months-long career preparation with persistent, evolving memory."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Register Routers ─────────────────────────────────────────────────────

from api.routes.auth import router as auth_router
from api.routes.onboarding import router as onboarding_router
from api.routes.chat import router as chat_router
from api.routes.memories import router as memories_router
from api.routes.applications import router as applications_router
from api.routes.reflections import router as reflections_router

app.include_router(auth_router)
app.include_router(onboarding_router)
app.include_router(chat_router)
app.include_router(memories_router)
app.include_router(applications_router)
app.include_router(reflections_router)


# ── Health Check ──────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "app": settings.app_name,
        "version": "1.0.0",
    }


@app.get("/", tags=["System"])
async def root():
    """Root endpoint with API information."""
    return {
        "app": settings.app_name,
        "description": "AI Career Copilot — Your persistent AI career companion",
        "docs": "/docs",
        "health": "/health",
    }

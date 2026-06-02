"""
Chat routes — the main conversational endpoint with SSE streaming,
memory injection, and post-response extraction.
"""

import json
import logging
import hashlib
import uuid
from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field
from fastapi import APIRouter, BackgroundTasks, HTTPException, status, Query
from fastapi.responses import StreamingResponse
from sqlalchemy import select, desc

from api.deps import DbSession, CurrentUser
from db.models import ChatSession, ResponseLog, Memory

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/chat", tags=["Chat"])


# ── Schemas ──────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=10000)
    session_id: Optional[str] = Field(
        default=None,
        description="Existing session ID to continue, or null for new session"
    )


class ChatResponse(BaseModel):
    session_id: str
    response: str
    memories_used: list[dict] = []


class SessionSummary(BaseModel):
    id: str
    title: str | None
    created_at: str
    message_count: int
    is_active: bool


class ExplainResponse(BaseModel):
    session_id: str
    query: str
    memories_used: list[dict]
    explanation: str


# ── Background post-processing ────────────────────────────────────────────

async def _post_chat_extraction(
    user_id: str,
    session_id: str,
    conversation: list[dict],
):
    """
    Background task: After LLM responds, extract and store new memories.
    Runs semantic, episodic, and preference extractors in parallel.
    """
    from db.session import async_session_factory
    from memory.orchestrator import MemoryOrchestrator

    orchestrator = MemoryOrchestrator()

    async with async_session_factory() as db:
        try:
            await orchestrator.post_process(
                user_id=user_id,
                conversation=conversation,
                session_id=session_id,
                db=db,
            )
            await db.commit()
            logger.info(f"Post-chat extraction completed for session {session_id}")
        except Exception as e:
            logger.error(f"Post-chat extraction failed: {e}")
            await db.rollback()


# ── SSE Streaming Generator ──────────────────────────────────────────────

async def _stream_chat_response(
    user_id: str,
    user_message: str,
    session: ChatSession,
    memories: list,
    user_profile: dict,
    graph_context: list,
    db,
    background_tasks: BackgroundTasks,
):
    """
    Generator that streams the LLM response as Server-Sent Events.
    After streaming completes, triggers background memory extraction.
    """
    from llm.llm_client import LLMClient
    from llm.prompt_builder import PromptBuilder

    llm = LLMClient()
    prompt_builder = PromptBuilder()

    # Build prompt with memories injected
    messages = prompt_builder.build_chat_prompt(
        user_query=user_message,
        memories=memories,
        user_profile=user_profile or {},
        chat_history=session.messages[-10:] if session.messages else [],  # Last 10 messages
        graph_context=graph_context,
    )

    full_response = ""

    try:
        # Stream from LLM
        async for chunk in await llm.chat(messages=messages, stream=True):
            if chunk:
                full_response += chunk
                # SSE format
                data = json.dumps({"type": "token", "content": chunk})
                yield f"data: {data}\n\n"

        # Send completion event with memory attribution
        memory_info = [
            {
                "id": m.id,
                "content": m.content[:100],
                "type": m.memory_type.value if hasattr(m.memory_type, 'value') else str(m.memory_type),
                "importance": m.importance_score,
            }
            for m in memories
        ]

        completion_data = json.dumps({
            "type": "done",
            "memories_used": memory_info,
            "session_id": session.id,
        })
        yield f"data: {completion_data}\n\n"

        # Update session with new messages
        timestamp = datetime.now(timezone.utc).isoformat()
        session.messages = session.messages + [
            {"role": "user", "content": user_message, "timestamp": timestamp},
            {"role": "assistant", "content": full_response, "timestamp": timestamp},
        ]
        session.memories_used = (session.memories_used or []) + [
            {"query": user_message[:200], "memory_ids": [m.id for m in memories]}
        ]

        # Generate title from first message if none exists
        if not session.title and len(session.messages) <= 2:
            session.title = user_message[:100]

        # Update conversation hash
        conv_text = json.dumps(session.messages[-2:])  # Last exchange
        session.conversation_hash = hashlib.sha256(conv_text.encode()).hexdigest()

        await db.flush()

        # Log response for explainability
        response_hash = hashlib.sha256(full_response[:500].encode()).hexdigest()
        log = ResponseLog(
            user_id=session.user_id,
            session_id=session.id,
            query=user_message[:500],
            response_preview=full_response[:500],
            memories_injected=memory_info,
            response_hash=response_hash,
        )
        db.add(log)
        await db.flush()

        # Trigger background extraction
        background_tasks.add_task(
            _post_chat_extraction,
            session.user_id,
            session.id,
            session.messages[-2:],  # Just the latest exchange
        )

    except Exception as e:
        logger.error(f"Streaming error: {e}")
        error_data = json.dumps({"type": "error", "content": str(e)})
        yield f"data: {error_data}\n\n"


# ── Routes ───────────────────────────────────────────────────────────────

@router.post("")
async def chat(
    request: ChatRequest,
    current_user: CurrentUser,
    db: DbSession,
    background_tasks: BackgroundTasks,
):
    """
    Main chat endpoint. Streams the response via SSE.
    
    Flow:
    1. Retrieve/create chat session
    2. Memory orchestrator pre-processes (retrieval pipeline)
    3. Stream LLM response with injected memories
    4. Background: extract new memories from conversation
    """
    from memory.orchestrator import MemoryOrchestrator
    from memory.retrieval.graph_retriever import GraphRetriever

    orchestrator = MemoryOrchestrator()

    # Get or create session
    if request.session_id:
        result = await db.execute(
            select(ChatSession).where(
                ChatSession.id == request.session_id,
                ChatSession.user_id == current_user.id,
            )
        )
        session = result.scalar_one_or_none()
        if not session:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Chat session not found",
            )
    else:
        session = ChatSession(
            user_id=current_user.id,
            messages=[],
        )
        db.add(session)
        await db.flush()

    # Pre-process: retrieve relevant memories
    try:
        memories = await orchestrator.pre_process(
            user_id=current_user.id,
            query=request.message,
            db=db,
        )
    except Exception as e:
        logger.warning(f"Memory retrieval failed, continuing without memories: {e}")
        memories = []

    # Get graph context (non-blocking)
    graph_context = []
    try:
        graph_retriever = GraphRetriever()
        graph_context = await graph_retriever.get_related_context(
            user_id=current_user.id,
            query=request.message,
        )
    except Exception as e:
        logger.warning(f"Graph retrieval failed (Neo4j may not be running): {e}")

    # Stream response
    return StreamingResponse(
        _stream_chat_response(
            user_id=current_user.id,
            user_message=request.message,
            session=session,
            memories=memories,
            user_profile=current_user.profile,
            graph_context=graph_context,
            db=db,
            background_tasks=background_tasks,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/sync", response_model=ChatResponse)
async def chat_sync(
    request: ChatRequest,
    current_user: CurrentUser,
    db: DbSession,
    background_tasks: BackgroundTasks,
):
    """
    Non-streaming chat endpoint for simpler clients.
    Returns the complete response at once.
    """
    from memory.orchestrator import MemoryOrchestrator
    from llm.llm_client import LLMClient
    from llm.prompt_builder import PromptBuilder

    orchestrator = MemoryOrchestrator()
    llm = LLMClient()
    prompt_builder = PromptBuilder()

    # Get or create session
    if request.session_id:
        result = await db.execute(
            select(ChatSession).where(
                ChatSession.id == request.session_id,
                ChatSession.user_id == current_user.id,
            )
        )
        session = result.scalar_one_or_none()
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
    else:
        session = ChatSession(user_id=current_user.id, messages=[])
        db.add(session)
        await db.flush()

    # Retrieve memories
    try:
        memories = await orchestrator.pre_process(
            user_id=current_user.id,
            query=request.message,
            db=db,
        )
    except Exception:
        memories = []

    # Build prompt and get response
    messages = prompt_builder.build_chat_prompt(
        user_query=request.message,
        memories=memories,
        user_profile=current_user.profile or {},
        chat_history=session.messages[-10:] if session.messages else [],
    )

    response = await llm.chat(messages=messages, stream=False)

    # Update session
    timestamp = datetime.now(timezone.utc).isoformat()
    session.messages = session.messages + [
        {"role": "user", "content": request.message, "timestamp": timestamp},
        {"role": "assistant", "content": response, "timestamp": timestamp},
    ]
    if not session.title:
        session.title = request.message[:100]

    await db.flush()

    # Background extraction
    background_tasks.add_task(
        _post_chat_extraction,
        current_user.id,
        session.id,
        session.messages[-2:],
    )

    memory_info = [
        {
            "id": m.id,
            "content": m.content[:100],
            "type": m.memory_type.value if hasattr(m.memory_type, 'value') else str(m.memory_type),
        }
        for m in memories
    ]

    return ChatResponse(
        session_id=session.id,
        response=response,
        memories_used=memory_info,
    )


@router.get("/sessions", response_model=list[SessionSummary])
async def list_sessions(
    current_user: CurrentUser,
    db: DbSession,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    """List user's chat sessions, most recent first."""
    result = await db.execute(
        select(ChatSession)
        .where(ChatSession.user_id == current_user.id)
        .order_by(desc(ChatSession.created_at))
        .limit(limit)
        .offset(offset)
    )
    sessions = result.scalars().all()

    return [
        SessionSummary(
            id=s.id,
            title=s.title,
            created_at=s.created_at.isoformat() if s.created_at else "",
            message_count=len(s.messages) if s.messages else 0,
            is_active=s.is_active,
        )
        for s in sessions
    ]


@router.get("/sessions/{session_id}/messages")
async def get_session_messages(
    session_id: str,
    current_user: CurrentUser,
    db: DbSession,
):
    """Get all messages in a chat session."""
    result = await db.execute(
        select(ChatSession).where(
            ChatSession.id == session_id,
            ChatSession.user_id == current_user.id,
        )
    )
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    return {
        "session_id": session.id,
        "title": session.title,
        "messages": session.messages,
        "created_at": session.created_at.isoformat() if session.created_at else "",
    }


@router.get("/sessions/{session_id}/explain", response_model=list[dict])
async def explain_session(
    session_id: str,
    current_user: CurrentUser,
    db: DbSession,
):
    """
    Get explainability data for a session — which memories were used 
    to generate each response and why.
    """
    result = await db.execute(
        select(ResponseLog)
        .where(
            ResponseLog.session_id == session_id,
            ResponseLog.user_id == current_user.id,
        )
        .order_by(ResponseLog.created_at)
    )
    logs = result.scalars().all()

    return [
        {
            "query": log.query,
            "response_preview": log.response_preview,
            "memories_injected": log.memories_injected,
            "timestamp": log.created_at.isoformat() if log.created_at else "",
        }
        for log in logs
    ]

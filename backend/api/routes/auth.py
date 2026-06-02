"""
Authentication routes — register, login, profile.
"""

import logging
from pydantic import BaseModel, EmailStr, Field
from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select

from api.deps import DbSession, CurrentUser
from db.models import User
from core.security import hash_password, verify_password, create_access_token

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/auth", tags=["Authentication"])


# ── Schemas ──────────────────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=6, max_length=128)
    full_name: str = Field(min_length=1, max_length=255)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: str
    email: str
    full_name: str
    is_onboarded: bool


class UserProfileResponse(BaseModel):
    id: str
    email: str
    full_name: str
    profile: dict | None
    is_onboarded: bool

    model_config = {"from_attributes": True}


# ── Routes ───────────────────────────────────────────────────────────────

@router.post("/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
async def register(request: RegisterRequest, db: DbSession):
    """Register a new user account."""
    # Check if email already exists
    existing = await db.execute(select(User).where(User.email == request.email))
    if existing.scalar_one_or_none():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email already registered",
        )

    # Create user
    user = User(
        email=request.email,
        hashed_password=hash_password(request.password),
        full_name=request.full_name,
    )
    db.add(user)
    await db.flush()  # Get the generated ID

    # Generate JWT
    token = create_access_token({"sub": user.id, "email": user.email})

    logger.info(f"New user registered: {user.email}")

    return AuthResponse(
        access_token=token,
        user_id=user.id,
        email=user.email,
        full_name=user.full_name,
        is_onboarded=False,
    )


@router.post("/login", response_model=AuthResponse)
async def login(request: LoginRequest, db: DbSession):
    """Login with email and password."""
    result = await db.execute(select(User).where(User.email == request.email))
    user = result.scalar_one_or_none()

    if not user or not verify_password(request.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )

    token = create_access_token({"sub": user.id, "email": user.email})

    logger.info(f"User logged in: {user.email}")

    return AuthResponse(
        access_token=token,
        user_id=user.id,
        email=user.email,
        full_name=user.full_name,
        is_onboarded=user.is_onboarded,
    )


@router.get("/me", response_model=UserProfileResponse)
async def get_profile(current_user: CurrentUser):
    """Get current user's profile."""
    return UserProfileResponse.model_validate(current_user)

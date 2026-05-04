"""
Authentication API - Signup, Login, and user management
"""
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, EmailStr
from sqlalchemy.orm import Session
import uuid

from app.core.dependencies import get_db
from app.core.security import (
    get_password_hash,
    verify_password,
    create_access_token,
    get_current_user,
)
from app.models.user import User

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


# ─────────────────────────────────────────────
# Pydantic Schemas
# ─────────────────────────────────────────────

class SignupRequest(BaseModel):
    full_name: str
    email: EmailStr
    password: str


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: int
    user_id_str: str
    full_name: str
    email: EmailStr


class UserInfo(BaseModel):
    user_id: int
    user_id_str: str
    full_name: str
    email: EmailStr
    created_at: str


# ─────────────────────────────────────────────
# SIGNUP ENDPOINT
# ─────────────────────────────────────────────

@router.post("/signup", response_model=AuthResponse)
def signup(payload: SignupRequest, db: Session = Depends(get_db)):
    """Register a new user"""

    existing = db.query(User).filter(
        User.email == payload.email.lower().strip()
    ).first()

    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email already registered"
        )

    hashed = get_password_hash(payload.password)
    user_id_str = f"USER_{uuid.uuid4().hex[:8].upper()}"

    user = User(
        user_id=user_id_str,
        full_name=payload.full_name.strip(),
        email=payload.email.lower().strip(),
        password_hash=hashed
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token(user_id=user.id)

    return AuthResponse(
        access_token=token,
        user_id=user.id,
        user_id_str=user.user_id,
        full_name=user.full_name,
        email=user.email
    )


# ─────────────────────────────────────────────
# LOGIN ENDPOINT
# ─────────────────────────────────────────────

@router.post("/login", response_model=AuthResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    """Authenticate user and return JWT token"""

    user = db.query(User).filter(
        User.email == payload.email.lower().strip()
    ).first()

    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password"
        )

    if not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password"
        )

    token = create_access_token(user_id=user.id)

    return AuthResponse(
        access_token=token,
        user_id=user.id,
        user_id_str=user.user_id,
        full_name=user.full_name,
        email=user.email
    )


# ─────────────────────────────────────────────
# GET CURRENT USER INFO (Protected Route)
# ─────────────────────────────────────────────

@router.get("/me", response_model=UserInfo)
def get_me(current_user: User = Depends(get_current_user)):
    """
    Get current authenticated user's information
    Requires: Authorization: Bearer <token>
    """
    return UserInfo(
        user_id=current_user.id,
        user_id_str=current_user.user_id,
        full_name=current_user.full_name,
        email=current_user.email,
        created_at=current_user.created_at.isoformat() if current_user.created_at else ""
    )
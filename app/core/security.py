"""
Security utilities - Password hashing and JWT tokens
"""
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import Depends, HTTPException, status
#from fastapi.security import OAuth2PasswordBearer
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jose import jwt, JWTError
from passlib.context import CryptContext
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.dependencies import get_db

settings = get_settings()

# Password hashing (bcrypt)
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


http_bearer = HTTPBearer()



# ─────────────────────────────────────────────
# Password helpers
# ─────────────────────────────────────────────

# def get_password_hash(password: str) -> str:
#     """Hash a password using bcrypt"""
#     return pwd_context.hash(password)


# def verify_password(plain_password: str, hashed_password: str) -> bool:
#     """Verify a password against its hash"""
#     return pwd_context.verify(plain_password, hashed_password)


def hash_password(password: str) -> str:
    # Truncate to 72 bytes — bcrypt limit
    password = password[:72]
    return pwd_context.hash(password)

def verify_password(plain_password: str, hashed_password: str) -> bool:
    # Truncate to 72 bytes — bcrypt limit
    plain_password = plain_password[:72]
    return pwd_context.verify(plain_password, hashed_password)

# ─────────────────────────────────────────────
# JWT helpers
# ─────────────────────────────────────────────

def create_access_token(user_id: int, expires_minutes: Optional[int] = None) -> str:
    """
    Create JWT token that stores user_id in "sub"
    """
    if expires_minutes is None:
        expires_minutes = settings.jwt_access_token_exp_minutes

    expire = datetime.now(timezone.utc) + timedelta(minutes=expires_minutes)

    payload = {
        "sub": str(user_id),
        "exp": expire,
        "iat": datetime.now(timezone.utc),
    }

    return jwt.encode(
        payload,
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm
    )


def verify_token(token: str) -> int:
    """
    Decode JWT, return user_id (database ID)
    """
    try:
        decoded = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm]
        )
        user_id_str = decoded.get("sub")
        if not user_id_str:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token"
            )
        return int(user_id_str)
    except JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token"
        )


# ─────────────────────────────────────────────
# Dependency: Get current authenticated user
# ─────────────────────────────────────────────

def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(http_bearer),
    db: Session = Depends(get_db),
):
    token = credentials.credentials
    """
    Dependency that extracts user from JWT token.
    User is imported here to avoid circular imports.
    Use in endpoints like: current_user = Depends(get_current_user)
    """
    from app.models.user import User  # imported here to break circular import

    user_id = verify_token(token)

    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found"
        )

    return user
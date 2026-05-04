"""
Ask API - Let users chat with AI about venues
"""
from fastapi import APIRouter, Depends
from pydantic import BaseModel
from typing import Optional
from sqlalchemy.orm import Session

from app.core.dependencies import get_db
from app.core.security import get_current_user
from app.models.user import User
from app.services.chat_service import ask_about_venues

router = APIRouter(prefix="/api/ask", tags=["Ask AI"])


class AskRequest(BaseModel):
    question: str
    city: Optional[str] = None


@router.post("/")
def ask_ai(
    request: AskRequest,
    current_user: User = Depends(get_current_user)
):
    """Ask the AI about venues or travel tips"""
    answer = ask_about_venues(
        question=request.question,
        city=request.city
    )
    return {
        "question": request.question,
        "answer": answer,
        "city": request.city
    }
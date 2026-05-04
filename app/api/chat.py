"""
Chat API - Dynamic AI-powered conversation flow for Guidora
Replaces static state machine with NLP preference extraction.
States: GREETING -> EXTRACTING -> CONFIRMING -> REFINING -> DONE
"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import text
from pydantic import BaseModel
from typing import Optional, List
import uuid
import json
import copy
from sqlalchemy.orm.attributes import flag_modified

from app.core.dependencies import get_db
from app.core.config import get_settings
from app.core.security import get_current_user
from app.models import UserSession
from app.models.user import User
from app.ml.preference_extractor import extract_preferences, format_confirmation

router = APIRouter()
settings = get_settings()


# ─────────────────────────────────────────────
# REQUEST / RESPONSE MODELS
# ─────────────────────────────────────────────

class ChatMessage(BaseModel):
    session_id: Optional[str] = None
    message: str


class ChatResponse(BaseModel):
    session_id: str
    state: str
    bot_message: str
    options: Optional[List[str]] = None
    is_done: bool = False
    preferences: Optional[dict] = None


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def _save_prefs(session, db, new_prefs: dict, new_state: str):
    """Save preferences safely to avoid SQLAlchemy JSON mutation bug"""
    session.preferences = copy.deepcopy(new_prefs)
    session.state = new_state
    flag_modified(session, "preferences")
    db.commit()
    db.refresh(session)


def _is_confirmation(text: str) -> bool:
    """Check if user is confirming (yes/ok/sure/generate etc.)"""
    confirmations = [
        "yes", "yeah", "yep", "ok", "okay", "sure",
        "correct", "right", "good", "perfect", "great",
        "sounds good", "go ahead", "generate", "let's go",
        "lets go", "do it", "proceed", "confirm", "yup",
        "definitely", "absolutely", "of course"
    ]
    text_lower = text.lower().strip()
    return any(c in text_lower for c in confirmations)


def _is_rejection(text: str) -> bool:
    """Check if user wants to change something"""
    rejections = [
        "no", "nope", "change", "different", "wrong",
        "not", "instead", "rather", "actually", "wait",
        "modify", "update", "edit", "fix"
    ]
    text_lower = text.lower().strip()
    return any(r in text_lower for r in rejections)


def _missing_required(prefs: dict) -> str:
    """Check what required preference is missing, return question"""
    if not prefs.get("city"):
        return "Which city would you like to visit?"
    if not prefs.get("budget"):
        return "What is your budget? (cheap / moderate / expensive / luxury)"
    return None


# ─────────────────────────────────────────────
# GREETING MESSAGES
# ─────────────────────────────────────────────

GREETING_MESSAGE = """Hi! I am your Guidora AI travel assistant.

Tell me about your ideal trip in one message! For example:
- "I want a romantic trip in Istanbul, moderate budget, vegetarian"
- "Adventure activities in Amman, cheap budget, halal food"
- "Luxury family experience in Dubai"

Just describe what you want and I will plan it for you!"""


# ─────────────────────────────────────────────
# MAIN CHAT ENDPOINT
# ─────────────────────────────────────────────

@router.post("/message", response_model=ChatResponse)
def handle_message(
    request: ChatMessage,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Dynamic AI chat endpoint.

    States:
    GREETING    -> User sees welcome message
    EXTRACTING  -> NLP extracts preferences from user message
    CONFIRMING  -> Bot confirms what it understood, user says yes/no
    REFINING    -> User wants to change something
    DONE        -> All preferences confirmed, ready to generate
    """

    # ── Get or Create Session ──
    if request.session_id:
        session = db.query(UserSession).filter(
            UserSession.session_id == request.session_id
        ).first()
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        if session.user_id != current_user.user_id:
            raise HTTPException(status_code=403, detail="Access denied")
    else:
        # New session — show greeting
        session = UserSession(
            session_id=str(uuid.uuid4()),
            user_id=current_user.user_id,
            state="GREETING",
            preferences={}
        )
        db.add(session)
        db.commit()
        db.refresh(session)

        return ChatResponse(
            session_id=session.session_id,
            state="GREETING",
            bot_message=GREETING_MESSAGE,
            options=[]
        )

    prefs = copy.deepcopy(session.preferences) if session.preferences else {}
    current_state = session.state
    user_input = request.message.strip()

    print(f"DEBUG: state={current_state}, input={user_input}")

    # ─────────────────────────────────────────────
    # STATE: GREETING
    # User just sent their first message
    # ─────────────────────────────────────────────
    if current_state == "GREETING":

        # Extract preferences from user's free text
        extracted = extract_preferences(user_input)
        prefs.update(extracted)

        # Check if city was found
        missing = _missing_required(prefs)

        if missing:
            # City not found — ask specifically
            _save_prefs(session, db, prefs, "EXTRACTING")
            return ChatResponse(
                session_id=session.session_id,
                state="EXTRACTING",
                bot_message=(
                    f"I understood some of your preferences but need a bit more info.\n\n"
                    f"{missing}"
                ),
                options=[],
                preferences=prefs
            )

        # All required info found — confirm with user
        confirmation = format_confirmation(prefs)
        _save_prefs(session, db, prefs, "CONFIRMING")

        return ChatResponse(
            session_id=session.session_id,
            state="CONFIRMING",
            bot_message=confirmation,
            options=["Yes, generate my itinerary!", "No, let me change something"],
            preferences=prefs
        )

    # ─────────────────────────────────────────────
    # STATE: EXTRACTING
    # We asked for more info (city/budget missing)
    # ─────────────────────────────────────────────
    elif current_state == "EXTRACTING":

        # Try to extract from the new message
        new_extracted = extract_preferences(user_input)

        # Merge — only update fields that were found
        if new_extracted.get("city_found"):
            prefs["city"]    = new_extracted["city"]
            prefs["country"] = new_extracted["country"]
            prefs["region"]  = new_extracted["region"]

        if new_extracted.get("budget"):
            prefs["budget"]       = new_extracted["budget"]
            prefs["budget_label"] = new_extracted["budget_label"]

        if new_extracted.get("attractions"):
            prefs["attractions"] = new_extracted["attractions"]

        if new_extracted.get("dietary"):
            prefs["dietary"] = new_extracted["dietary"]

        if new_extracted.get("vibe") and new_extracted["vibe"] != "general":
            prefs["vibe"] = new_extracted["vibe"]

        # Check again if still missing
        missing = _missing_required(prefs)

        if missing:
            _save_prefs(session, db, prefs, "EXTRACTING")
            return ChatResponse(
                session_id=session.session_id,
                state="EXTRACTING",
                bot_message=f"Got it! But I still need to know: {missing}",
                options=[],
                preferences=prefs
            )

        # Now have everything — confirm
        confirmation = format_confirmation(prefs)
        _save_prefs(session, db, prefs, "CONFIRMING")

        return ChatResponse(
            session_id=session.session_id,
            state="CONFIRMING",
            bot_message=confirmation,
            options=["Yes, generate my itinerary!", "No, let me change something"],
            preferences=prefs
        )

    # ─────────────────────────────────────────────
    # STATE: CONFIRMING
    # Bot showed summary, waiting for yes/no
    # ─────────────────────────────────────────────
    elif current_state == "CONFIRMING":

        if _is_confirmation(user_input):
            # User confirmed — move to DONE
            _save_prefs(session, db, prefs, "DONE")
            return ChatResponse(
                session_id=session.session_id,
                state="DONE",
                bot_message=(
                    "Perfect! I have everything I need.\n"
                    "Tap the button below to generate your personalized itinerary!"
                ),
                is_done=True,
                preferences=prefs
            )

        elif _is_rejection(user_input):
            # User wants to change something
            _save_prefs(session, db, prefs, "REFINING")
            return ChatResponse(
                session_id=session.session_id,
                state="REFINING",
                bot_message=(
                    "No problem! What would you like to change?\n\n"
                    "You can say things like:\n"
                    "- \"Change city to Dubai\"\n"
                    "- \"Make it luxury budget\"\n"
                    "- \"Add outdoor activities\"\n"
                    "- \"I am also vegan\""
                ),
                options=[],
                preferences=prefs
            )

        else:
            # Unclear response — try extracting from it
            new_extracted = extract_preferences(user_input)
            if new_extracted.get("city_found") or new_extracted.get("budget"):
                # Looks like they gave new preferences
                prefs.update(new_extracted)
                confirmation = format_confirmation(prefs)
                _save_prefs(session, db, prefs, "CONFIRMING")
                return ChatResponse(
                    session_id=session.session_id,
                    state="CONFIRMING",
                    bot_message=f"Updated! Here is the new summary:\n\n{confirmation}",
                    options=["Yes, generate my itinerary!", "No, let me change something"],
                    preferences=prefs
                )

            # Still unclear
            return ChatResponse(
                session_id=session.session_id,
                state="CONFIRMING",
                bot_message=(
                    "Just let me know — shall I generate your itinerary with "
                    "these preferences, or would you like to change something?"
                ),
                options=["Yes, generate my itinerary!", "No, let me change something"],
                preferences=prefs
            )

    # ─────────────────────────────────────────────
    # STATE: REFINING
    # User wants to change something
    # ─────────────────────────────────────────────
    elif current_state == "REFINING":

        # Extract new preferences from refinement message
        new_extracted = extract_preferences(user_input)

        # Merge changes
        if new_extracted.get("city_found"):
            prefs["city"]    = new_extracted["city"]
            prefs["country"] = new_extracted["country"]
            prefs["region"]  = new_extracted["region"]

        if new_extracted.get("budget"):
            prefs["budget"]       = new_extracted["budget"]
            prefs["budget_label"] = new_extracted["budget_label"]

        if new_extracted.get("attractions"):
            existing = prefs.get("attractions", [])
            new_attrs = new_extracted["attractions"]
            # Merge without duplicates
            merged = list(set(existing + new_attrs))
            prefs["attractions"] = merged

        if new_extracted.get("dietary"):
            existing = prefs.get("dietary", [])
            new_diet = new_extracted["dietary"]
            merged = list(set(existing + new_diet))
            prefs["dietary"] = merged

        if new_extracted.get("vibe") and new_extracted["vibe"] != "general":
            prefs["vibe"] = new_extracted["vibe"]

        # Show updated confirmation
        confirmation = format_confirmation(prefs)
        _save_prefs(session, db, prefs, "CONFIRMING")

        return ChatResponse(
            session_id=session.session_id,
            state="CONFIRMING",
            bot_message=f"Got it! Here is the updated summary:\n\n{confirmation}",
            options=["Yes, generate my itinerary!", "No, let me change something"],
            preferences=prefs
        )

    # ─────────────────────────────────────────────
    # STATE: DONE
    # ─────────────────────────────────────────────
    elif current_state == "DONE":
        return ChatResponse(
            session_id=session.session_id,
            state="DONE",
            bot_message=(
                "Your preferences are ready! "
                "Tap Generate My Day Plan to create your itinerary."
            ),
            is_done=True,
            preferences=prefs
        )

    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown state: {current_state}"
        )


# ─────────────────────────────────────────────
# RESET SESSION
# ─────────────────────────────────────────────

@router.post("/reset")
def reset_session(
    session_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Reset a session to start planning again"""
    session = db.query(UserSession).filter(
        UserSession.session_id == session_id
    ).first()

    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    if session.user_id != current_user.user_id:
        raise HTTPException(status_code=403, detail="Access denied")

    session.state = "GREETING"
    session.preferences = {}
    session.generated_itinerary = None
    flag_modified(session, "preferences")
    db.commit()

    return {"message": "Session reset successfully", "session_id": session_id}


# ─────────────────────────────────────────────
# GET SESSION
# ─────────────────────────────────────────────

@router.get("/session/{session_id}")
def get_session(
    session_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Get current session state and preferences"""
    session = db.query(UserSession).filter(
        UserSession.session_id == session_id
    ).first()

    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    if session.user_id != current_user.user_id:
        raise HTTPException(status_code=403, detail="Access denied")

    return session.to_dict()


# ─────────────────────────────────────────────
# GET USER SESSIONS
# ─────────────────────────────────────────────

@router.get("/my-sessions")
def get_my_sessions(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Get all sessions for the current user"""
    sessions = db.query(UserSession).filter(
        UserSession.user_id == current_user.user_id
    ).order_by(UserSession.created_at.desc()).all()

    return {
        "user_id": current_user.user_id,
        "total_sessions": len(sessions),
        "sessions": [s.to_dict() for s in sessions]
    }


# ─────────────────────────────────────────────
# DEBUG (remove in production)
# ─────────────────────────────────────────────

@router.get("/debug/all-sessions")
def debug_all_sessions(db: Session = Depends(get_db)):
    sessions = db.query(UserSession).all()
    return [
        {
            "session_id": s.session_id,
            "user_id": s.user_id,
            "state": s.state,
            "preferences": s.preferences
        }
        for s in sessions
    ]
"""
User Profile & Settings API
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from pydantic import BaseModel, EmailStr

from app.core.dependencies import get_db
from app.core.security import get_current_user, get_password_hash, verify_password
from app.models.user import User
from app.models.session import UserSession


router = APIRouter(prefix="/api/user", tags=["User"])


# SCHEMAS

class ChangeNameRequest(BaseModel):
    full_name: str

class ChangeEmailRequest(BaseModel):
    new_email: EmailStr

class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str


# GET PROFILE

@router.get("/profile")
def get_profile(current_user: User = Depends(get_current_user)):
    return {
        "user_id": current_user.user_id,
        "full_name": current_user.full_name,
        "email": current_user.email,
        "created_at": current_user.created_at.isoformat() if current_user.created_at else ""
    }


# CHANGE NAME

@router.put("/change-name")
def change_name(
    payload: ChangeNameRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    current_user.full_name = payload.full_name.strip()
    db.commit()
    return {"message": "Name updated successfully", "full_name": current_user.full_name}



# CHANGE EMAIL

@router.put("/change-email")
def change_email(
    payload: ChangeEmailRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    existing = db.query(User).filter(User.email == payload.new_email.lower()).first()
    if existing:
        raise HTTPException(status_code=409, detail="Email already in use")
    
    current_user.email = payload.new_email.lower().strip()
    db.commit()
    return {"message": "Email updated successfully", "email": current_user.email}


# CHANGE PASSWORD

@router.put("/change-password")
def change_password(
    payload: ChangePasswordRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    if not verify_password(payload.current_password, current_user.password_hash):
        raise HTTPException(status_code=401, detail="Current password is incorrect")
    
    current_user.password_hash = get_password_hash(payload.new_password)
    db.commit()
    return {"message": "Password updated successfully"}


#ITINERARY HISTORY

@router.get("/itinerary-history")
def get_itinerary_history(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Get all generated itineraries for the current user"""
    sessions = db.query(UserSession).filter(
        UserSession.user_id == current_user.user_id,
        UserSession.generated_itinerary != None
    ).order_by(UserSession.created_at.desc()).all()

    history = []
    for s in sessions:
        itinerary = s.generated_itinerary
        history.append({
            "session_id": s.session_id,
            "city": itinerary.get("city"),
            "country": itinerary.get("country"),
            "total_stops": len(itinerary.get("stops", [])),
            "created_at": s.created_at.isoformat() if s.created_at else None
        })

    return {
        "total": len(history),
        "itineraries": history
    }
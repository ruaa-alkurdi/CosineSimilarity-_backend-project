"""
UserSession Model - Tracks conversation state and user preferences
"""
from sqlalchemy import Column, Integer, String, Text, DateTime, JSON
from sqlalchemy.sql import func
from app.core.base import Base


class UserSession(Base):
    """
    Stores user conversation sessions and preferences
    """
    __tablename__ = "user_sessions"
    
    # Primary Key
    id = Column(Integer, primary_key=True, index=True)
    
    # Session identifier (UUID from frontend or generated)
    session_id = Column(String(100), unique=True, nullable=False, index=True)
    
    # Optional user ID (if user is logged in)
    user_id = Column(String(100), index=True)
    
    # Current conversation state
    # States: GREETING, REGION_SELECTED, COUNTRY_SELECTED, CITY_SELECTED,
    #         BUDGET_SELECTED, ATTRACTIONS_SELECTED, DIETARY_SELECTED, etc.
    state = Column(String(50), nullable=False, default="GREETING")
    
    # Collected preferences (stored as JSON)
    # Example: {
    #   "region": "Arab Countries",
    #   "country": "Jordan",
    #   "city": "Amman",
    #   "budget": 2,  # Moderate
    #   "attractions": ["Museums", "Historical Sites"],
    #   "dietary": ["Halal", "Vegetarian"],
    #   "hotel_amenities": "Free WiFi, Pool"
    # }
    preferences = Column(JSON, default={})
    
    # Generated itinerary (if any) - stored as JSON
    generated_itinerary = Column(JSON)
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    def __repr__(self):
        return f"<UserSession(session_id={self.session_id}, user_id={self.user_id}, state={self.state})>"
    
    def to_dict(self):
        """Convert to dictionary for API responses"""
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "state": self.state,
            "preferences": self.preferences,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None
        }
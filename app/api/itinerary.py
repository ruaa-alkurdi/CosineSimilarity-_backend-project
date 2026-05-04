"""
Itinerary API - Generates personalized day plans
Uses ML Recommendation Model instead of dumb SQL filtering
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import Optional, List
import math

from app.core.dependencies import get_db
from app.core.security import get_current_user
from app.models import UserSession, Venue
from app.models.user import User
from app.ml.recommendation_model import recommendation_model

router = APIRouter()


# ─────────────────────────────────────────────
# REQUEST / RESPONSE MODELS
# ─────────────────────────────────────────────

class GenerateRequest(BaseModel):
    session_id: str


class VenueStop(BaseModel):
    order: int
    type: str
    venue_id: str
    name: str
    rating: Optional[float]
    price_level: Optional[int]
    latitude: float
    longitude: float
    address: Optional[str]
    description: Optional[str]
    categories: Optional[list] = None
    cuisines: Optional[list] = None
    dietary_restrictions: Optional[list] = None
    amenities: Optional[list] = None
    hotel_class: Optional[float] = None
    sentiment_label: Optional[str] = None
    sentiment_score: Optional[float] = None
    ml_score: Optional[float] = None


class ItineraryResponse(BaseModel):
    itinerary_id: str
    city: str
    country: str
    total_stops: int
    stops: List[VenueStop]


# ─────────────────────────────────────────────
# HELPER: Haversine Distance
# ─────────────────────────────────────────────

def haversine(lat1, lon1, lat2, lon2) -> float:
    """Calculate distance in km between two coordinates"""
    R = 6371
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (math.sin(dlat/2)**2 +
         math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2)
    return R * 2 * math.asin(math.sqrt(a))


# ─────────────────────────────────────────────
# HELPER: Optimize Route (Nearest Neighbor)
# ─────────────────────────────────────────────

def optimize_route(venues: list) -> list:
    """
    Sort venues so the route is efficient (no backtracking).
    Starts from hotel, then visits nearest venues one by one.
    UNCHANGED from original.
    """
    if len(venues) <= 1:
        return venues

    hotels  = [v for v in venues if v['type'] == 'hotel']
    others  = [v for v in venues if v['type'] != 'hotel']

    if not hotels:
        return venues

    route     = [hotels[0]]
    remaining = others.copy()

    while remaining:
        current = route[-1]
        nearest = min(
            remaining,
            key=lambda v: haversine(
                current['latitude'],  current['longitude'],
                v['latitude'],        v['longitude']
            )
        )
        route.append(nearest)
        remaining.remove(nearest)

    return route


# ─────────────────────────────────────────────
# HELPER: Fallback SQL (if ML returns nothing)
# ─────────────────────────────────────────────

def _sql_fallback(db: Session, city: str, venue_type: str,
                  budget: int, limit: int) -> list:
    """
    Simple SQL fallback in case ML model finds no results.
    Same as old logic.
    """
    query = db.query(Venue).filter(
        Venue.type == venue_type,
        Venue.city.ilike(f"%{city}%"),
        Venue.rating >= 3.5
    )
    if budget and venue_type in ('hotel', 'restaurant'):
        query = query.filter(Venue.price_level <= budget)

    venues = query.order_by(Venue.rating.desc()).limit(limit).all()

    return [
        {
            'venue_id':    v.venue_id,
            'name':        v.name,
            'type':        v.type,
            'city':        v.city,
            'country':     v.country,
            'latitude':    v.latitude,
            'longitude':   v.longitude,
            'rating':      v.rating,
            'price_level': v.price_level,
            'address':     v.address,
            'description': v.description,
            'categories':  v.categories,
            'cuisines':    v.cuisines,
            'dietary_restrictions': v.dietary_restrictions,
            'amenities':   v.amenities,
            'hotel_class': v.hotel_class,
            'sentiment_score': getattr(v, 'sentiment_score', 0.0),
            'sentiment_label': getattr(v, 'sentiment_label', 'neutral'),
            'score':       float(v.rating or 0) / 5.0,
        }
        for v in venues
    ]


# ─────────────────────────────────────────────
# MAIN GENERATE ENDPOINT
# ─────────────────────────────────────────────

@router.post("/generate", response_model=ItineraryResponse)
def generate_itinerary(
    request: GenerateRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Generate a personalized one-day itinerary using ML recommendation model.

    Pipeline:
    1. Get preferences from session
    2. Run ML recommendation model (replaces SQL filter)
    3. Select best hotel, attractions, restaurants
    4. Optimize route (nearest neighbor - unchanged)
    5. Save and return itinerary
    """

    # ── Get Session ──
    session = db.query(UserSession).filter(
        UserSession.session_id == request.session_id
    ).first()

    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    # Security check
    if session.user_id != current_user.user_id:
        raise HTTPException(status_code=403, detail="Access denied")

    prefs = session.preferences or {}
    city    = prefs.get("city", "")
    country = prefs.get("country", "")
    budget  = prefs.get("budget", 2)

    if not city:
        raise HTTPException(
            status_code=400,
            detail="No city selected in session"
        )

    print(f"\n{'='*60}")
    print(f"Generating itinerary for: {city}")
    print(f"Using ML Recommendation Model")
    print(f"Preferences: {prefs}")
    print(f"{'='*60}")

    # ── Step 1: Run ML Recommendation Model ──
    # This replaces the old SQL filter completely
    recommendations = recommendation_model.get_recommendations(
        db=db,
        preferences=prefs,
        top_k_per_type=5
    )

    ml_hotels      = recommendations.get('hotels', [])
    ml_restaurants = recommendations.get('restaurants', [])
    ml_attractions = recommendations.get('attractions', [])

    print(f"ML results — Hotels: {len(ml_hotels)}, "
          f"Restaurants: {len(ml_restaurants)}, "
          f"Attractions: {len(ml_attractions)}")

    # ── Step 2: Fallback to SQL if ML returns nothing ──
    if not ml_hotels:
        print("No ML hotels found, using SQL fallback")
        ml_hotels = _sql_fallback(db, city, 'hotel', budget, 5)

    if not ml_restaurants:
        print("No ML restaurants found, using SQL fallback")
        ml_restaurants = _sql_fallback(db, city, 'restaurant', budget, 5)

    if not ml_attractions:
        print("No ML attractions found, using SQL fallback")
        ml_attractions = _sql_fallback(db, city, 'attraction', budget, 5)

    # ── Step 3: Select Best Venues ──
    # Take top 1 hotel, top 2 restaurants, top 3 attractions
    selected_hotel       = ml_hotels[:1]
    selected_restaurants = ml_restaurants[:2]
    selected_attractions = ml_attractions[:3]

    all_venues = selected_hotel + selected_attractions + selected_restaurants

    if not all_venues:
        raise HTTPException(
            status_code=404,
            detail=f"No venues found for {city}. Try a different city."
        )

    print(f"Selected — Hotel: {len(selected_hotel)}, "
          f"Attractions: {len(selected_attractions)}, "
          f"Restaurants: {len(selected_restaurants)}")

    # ── Step 4: Optimize Route (UNCHANGED) ──
    optimized = optimize_route(all_venues)

    # ── Step 5: Build Response ──
    stops = []
    for i, venue in enumerate(optimized):
        stop = VenueStop(
            order=i + 1,
            type=venue['type'],
            venue_id=venue['venue_id'],
            name=venue['name'],
            rating=venue.get('rating'),
            price_level=venue.get('price_level'),
            latitude=venue['latitude'],
            longitude=venue['longitude'],
            address=venue.get('address'),
            description=venue.get('description'),
            categories=venue.get('categories'),
            cuisines=venue.get('cuisines'),
            dietary_restrictions=venue.get('dietary_restrictions'),
            amenities=venue.get('amenities'),
            hotel_class=venue.get('hotel_class'),
            sentiment_label=venue.get('sentiment_label'),
            sentiment_score=venue.get('sentiment_score'),
            ml_score=venue.get('score'),
        )
        stops.append(stop)

    # ── Step 6: Save Itinerary to Session ──
    session.generated_itinerary = {
        "city":         city,
        "country":      country,
        "total_stops":  len(stops),
        "stops":        [s.dict() for s in stops]
    }
    db.commit()

    print(f"\nItinerary generated successfully!")
    print(f"Total stops: {len(stops)}")
    for s in stops:
        print(f"  {s.order}. [{s.type}] {s.name} "
              f"(score={s.ml_score:.3f}, "
              f"sentiment={s.sentiment_label})")

    return ItineraryResponse(
        itinerary_id=session.session_id,
        city=city,
        country=country,
        total_stops=len(stops),
        stops=stops
    )


# ─────────────────────────────────────────────
# GET SAVED ITINERARY
# ─────────────────────────────────────────────

@router.get("/{session_id}")
def get_itinerary(
    session_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Get a previously generated itinerary"""
    session = db.query(UserSession).filter(
        UserSession.session_id == session_id
    ).first()

    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    if session.user_id != current_user.user_id:
        raise HTTPException(status_code=403, detail="Access denied")

    if not session.generated_itinerary:
        raise HTTPException(
            status_code=404,
            detail="No itinerary generated yet"
        )

    return session.generated_itinerary


# ─────────────────────────────────────────────
# REMOVE A VENUE FROM ITINERARY
# ─────────────────────────────────────────────

@router.delete("/{session_id}/remove/{venue_id}")
def remove_venue(
    session_id: str,
    venue_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Remove a venue from the generated itinerary"""
    session = db.query(UserSession).filter(
        UserSession.session_id == session_id
    ).first()

    if not session or not session.generated_itinerary:
        raise HTTPException(status_code=404, detail="Itinerary not found")

    if session.user_id != current_user.user_id:
        raise HTTPException(status_code=403, detail="Access denied")

    itinerary     = session.generated_itinerary
    original_stops = itinerary.get("stops", [])
    new_stops     = [s for s in original_stops if s["venue_id"] != venue_id]

    # Reorder
    for i, stop in enumerate(new_stops):
        stop["order"] = i + 1

    itinerary["stops"]       = new_stops
    itinerary["total_stops"] = len(new_stops)

    from sqlalchemy.orm.attributes import flag_modified
    session.generated_itinerary = itinerary
    flag_modified(session, "generated_itinerary")
    db.commit()

    return {
        "message":         "Venue removed",
        "remaining_stops": len(new_stops)
    }
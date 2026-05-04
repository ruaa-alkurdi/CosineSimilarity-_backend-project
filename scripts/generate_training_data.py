"""
Generate Q&A training pairs from venue data.
Used to fine-tune the sentence transformer.
Run: python scripts/generate_training_data.py
"""
import sys
import os
import json
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.database import SessionLocal
from app.models.venue import Venue

# ─────────────────────────────────────────────
# Question templates per venue type
# ─────────────────────────────────────────────

ATTRACTION_TEMPLATES = [
    "things to do in {city}",
    "best attractions in {city}",
    "what to visit in {city}",
    "top places to see in {city}",
    "must visit spots in {city}",
    "{category} in {city}",
    "best {category} to visit in {city}",
    "popular {category} in {city}",
    "where to find {category} in {city}",
    "famous places in {city}",
    "tourist attractions in {city}",
    "interesting places in {city}",
    "outdoor activities in {city}",
    "historical sites in {city}",
    "cultural experiences in {city}",
]

RESTAURANT_TEMPLATES = [
    "best restaurants in {city}",
    "where to eat in {city}",
    "good food in {city}",
    "top dining in {city}",
    "{cuisine} food in {city}",
    "best {cuisine} restaurant in {city}",
    "where to find {cuisine} in {city}",
    "{dietary} restaurant in {city}",
    "restaurants with {dietary} options in {city}",
    "cheap eats in {city}",
    "fine dining in {city}",
    "local food in {city}",
    "traditional food in {city}",
    "family restaurant in {city}",
    "romantic dinner in {city}",
]

HOTEL_TEMPLATES = [
    "best hotels in {city}",
    "where to stay in {city}",
    "good accommodation in {city}",
    "top hotels in {city}",
    "luxury hotel in {city}",
    "budget hotel in {city}",
    "cheap hotels in {city}",
    "hotel with {amenity} in {city}",
    "hotels near {city} center",
    "comfortable stay in {city}",
    "hotel with pool in {city}",
    "family hotel in {city}",
    "romantic hotel in {city}",
    "hotel with free wifi in {city}",
    "best place to sleep in {city}",
]


def build_venue_text(venue: Venue) -> str:
    """Build a rich text description of the venue for training"""
    parts = [f"{venue.name} is a {venue.type} in {venue.city}, {venue.country}."]

    if venue.description and str(venue.description) not in (
        'No description available for this attraction.',
        'No description available.', 'nan', 'None', 'null', ''
    ):
        parts.append(str(venue.description)[:400])

    if venue.categories:
        cats = venue.categories if isinstance(venue.categories, list) else []
        if cats:
            parts.append(f"Categories: {', '.join(str(c) for c in cats[:5])}.")

    if venue.cuisines:
        cuisines = venue.cuisines if isinstance(venue.cuisines, list) else []
        if cuisines:
            parts.append(f"Cuisines: {', '.join(str(c) for c in cuisines[:5])}.")

    if venue.dietary_restrictions:
        diet = venue.dietary_restrictions if isinstance(venue.dietary_restrictions, list) else []
        if diet:
            parts.append(f"Dietary options: {', '.join(str(d) for d in diet[:5])}.")

    if venue.amenities:
        amenities = venue.amenities if isinstance(venue.amenities, list) else []
        if amenities:
            parts.append(f"Amenities: {', '.join(str(a) for a in amenities[:5])}.")

    if venue.rating:
        parts.append(f"Rated {venue.rating}/5.")

    return ' '.join(parts)


def generate_questions_for_venue(venue: Venue) -> list:
    """Generate question templates filled with venue data"""
    city = venue.city or 'the city'
    questions = []

    if venue.type == 'attraction':
        templates = ATTRACTION_TEMPLATES
        categories = venue.categories or []
        category = categories[0] if categories else 'attraction'

        for template in templates:
            q = template.format(
                city=city.lower(),
                category=str(category).lower()
            )
            questions.append(q)

    elif venue.type == 'restaurant':
        templates = RESTAURANT_TEMPLATES
        cuisines = venue.cuisines or []
        cuisine = cuisines[0] if cuisines else 'local'
        dietary = venue.dietary_restrictions or []
        diet = dietary[0] if dietary else 'vegetarian'

        for template in templates:
            q = template.format(
                city=city.lower(),
                cuisine=str(cuisine).lower(),
                dietary=str(diet).lower()
            )
            questions.append(q)

    elif venue.type == 'hotel':
        templates = HOTEL_TEMPLATES
        amenities = venue.amenities or []
        amenity = amenities[0] if amenities else 'wifi'

        for template in templates:
            q = template.format(
                city=city.lower(),
                amenity=str(amenity).lower()
            )
            questions.append(q)

    return questions


def generate_training_data(db, max_venues: int = 5000) -> list:
    """
    Generate training pairs from venues.
    Each pair: (question, venue_text)
    """
    print("=" * 60)
    print("GUIDORA — Generating Fine-tuning Training Data")
    print("=" * 60)

    # Sample venues (mix of all types)
    attractions = db.query(Venue).filter(
        Venue.type == 'attraction',
        Venue.rating >= 3.5
    ).limit(max_venues // 3).all()

    restaurants = db.query(Venue).filter(
        Venue.type == 'restaurant',
        Venue.rating >= 3.5
    ).limit(max_venues // 3).all()

    hotels = db.query(Venue).filter(
        Venue.type == 'hotel',
        Venue.rating >= 3.5
    ).limit(max_venues // 3).all()

    all_venues = attractions + restaurants + hotels
    random.shuffle(all_venues)

    print(f"Venues selected: {len(all_venues):,}")
    print(f"  Attractions : {len(attractions):,}")
    print(f"  Restaurants : {len(restaurants):,}")
    print(f"  Hotels      : {len(hotels):,}\n")

    pairs = []

    for venue in all_venues:
        venue_text = build_venue_text(venue)
        questions = generate_questions_for_venue(venue)

        # Each question paired with venue text
        for question in questions:
            pairs.append({
                'query': question,
                'positive': venue_text,
                'venue_id': venue.venue_id,
                'venue_type': venue.type,
                'city': venue.city
            })

    random.shuffle(pairs)

    print(f"Total training pairs generated: {len(pairs):,}")
    return pairs


def save_training_data(pairs: list, output_path: str):
    """Save training pairs to JSON file"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(pairs, f, ensure_ascii=False, indent=2)

    print(f"Saved to: {output_path}")
    print(f"File size: {os.path.getsize(output_path) / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    db = SessionLocal()
    try:
        pairs = generate_training_data(db, max_venues=5000)

        output_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'data', 'training_data.json'
        )

        save_training_data(pairs, output_path)

        # Show sample pairs
        print("\n" + "=" * 60)
        print("SAMPLE TRAINING PAIRS")
        print("=" * 60)
        for pair in pairs[:3]:
            print(f"\nQuery   : {pair['query']}")
            print(f"Positive: {pair['positive'][:120]}...")
            print(f"Type    : {pair['venue_type']} in {pair['city']}")

        print("\n✅ Training data ready for fine-tuning!")

    finally:
        db.close()
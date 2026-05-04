"""
Content-Based Personalized Recommendation Model
Combines TF-IDF + sentiment scores + fine-tuned embeddings
to rank venues by user preference similarity.
"""
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
from sentence_transformers import SentenceTransformer
from sqlalchemy.orm import Session
from app.models.venue import Venue
import pickle

# ─────────────────────────────────────────────
# Load fine-tuned model
# ─────────────────────────────────────────────
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))),
    'saved_models', 'guidora-travel-transformer'
)

try:
    _embed_model = SentenceTransformer(MODEL_PATH)
    print("Recommendation model: loaded fine-tuned transformer")
except Exception:
    _embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    print("Recommendation model: loaded base transformer")


# ─────────────────────────────────────────────
# Feature weights
# How much each feature contributes to the score
# ─────────────────────────────────────────────
WEIGHTS = {
    'tfidf':     0.30,   # text similarity
    'embedding': 0.30,   # semantic similarity (fine-tuned)
    'sentiment': 0.15,   # venue sentiment score
    'rating':    0.15,   # star rating
    'price':     0.10,   # budget match
}


def _build_venue_text(venue: Venue) -> str:
    """Build rich text for TF-IDF from venue fields"""
    parts = []

    if venue.name:
        parts.append(str(venue.name))

    if venue.description and str(venue.description) not in (
        'No description available for this attraction.',
        'No description available.', 'nan', 'None', 'null', ''
    ):
        parts.append(str(venue.description)[:300])

    if venue.categories:
        cats = venue.categories if isinstance(venue.categories, list) else []
        parts.extend([str(c) for c in cats[:5]])

    if venue.cuisines:
        cuisines = venue.cuisines if isinstance(venue.cuisines, list) else []
        parts.extend([str(c) for c in cuisines[:5]])

    if venue.dietary_restrictions:
        diet = venue.dietary_restrictions \
            if isinstance(venue.dietary_restrictions, list) else []
        parts.extend([str(d) for d in diet[:5]])

    if venue.amenities:
        amenities = venue.amenities \
            if isinstance(venue.amenities, list) else []
        parts.extend([str(a) for a in amenities[:5]])

    if venue.review_tags and str(venue.review_tags) not in (
        'No review tags available', 'nan', 'None', 'null', ''
    ):
        parts.append(str(venue.review_tags)[:200])

    return ' '.join(parts).lower()


def _build_user_text(preferences: dict) -> str:
    """Build user preference text for TF-IDF matching"""
    parts = []

    if preferences.get('city'):
        parts.append(preferences['city'])

    if preferences.get('attractions'):
        parts.extend(preferences['attractions'])

    if preferences.get('dietary'):
        parts.extend(preferences['dietary'])

    if preferences.get('vibe') and preferences['vibe'] != 'general':
        parts.append(preferences['vibe'])

    # Add budget context
    budget = preferences.get('budget', 2)
    budget_text = {
        1: 'cheap affordable budget',
        2: 'moderate standard',
        3: 'expensive premium upscale',
        4: 'luxury exclusive finest'
    }
    parts.append(budget_text.get(budget, 'moderate'))

    return ' '.join(parts).lower()


def _price_match_score(venue_price: int, user_budget: int) -> float:
    """
    Score how well venue price matches user budget.
    Exact match = 1.0, difference penalized.
    """
    if venue_price is None:
        return 0.5  # neutral if unknown

    diff = abs(int(venue_price) - int(user_budget))
    scores = {0: 1.0, 1: 0.7, 2: 0.3, 3: 0.1}
    return scores.get(diff, 0.0)


def _dietary_match(venue: Venue, user_dietary: list) -> float:
    """
    Check if venue matches user dietary restrictions.
    Returns 1.0 if match, 0.5 if unknown, 0.0 if conflict.
    """
    if not user_dietary:
        return 1.0  # no restriction = always match

    venue_diet = venue.dietary_restrictions
    if not venue_diet:
        return 0.5  # unknown

    venue_diet_lower = [str(d).lower() for d in venue_diet]

    matches = 0
    for req in user_dietary:
        req_lower = req.lower()
        for vd in venue_diet_lower:
            if req_lower in vd or vd in req_lower:
                matches += 1
                break

    return matches / len(user_dietary)


class RecommendationModel:
    """
    Content-Based Personalized Recommendation Model.

    For each user request:
    1. Loads all venues in the requested city
    2. Scores each venue using multiple features
    3. Returns top-K venues per type (hotel/restaurant/attraction)
    """

    def get_recommendations(
        self,
        db: Session,
        preferences: dict,
        top_k_per_type: int = 5
    ) -> dict:
        """
        Main method: get personalized venue recommendations.

        Args:
            db: database session
            preferences: extracted from chat (city, budget, etc.)
            top_k_per_type: how many venues per type to return

        Returns:
            dict with keys 'hotels', 'restaurants', 'attractions'
            each containing ranked list of venues
        """
        city = preferences.get('city')
        if not city:
            return {'hotels': [], 'restaurants': [], 'attractions': []}

        print(f"\nGenerating recommendations for: {city}")
        print(f"Preferences: {preferences}")

        # Load all venues in the city
        venues = db.query(Venue).filter(
            Venue.city.ilike(f"%{city}%")
        ).all()

        if not venues:
            print(f"No venues found for city: {city}")
            return {'hotels': [], 'restaurants': [], 'attractions': []}

        print(f"Found {len(venues)} venues in {city}")

        # Score all venues
        scored = self._score_venues(venues, preferences)

        # Separate by type and get top K each
        hotels = sorted(
            [v for v in scored if v['type'] == 'hotel'],
            key=lambda x: x['score'], reverse=True
        )[:top_k_per_type]

        restaurants = sorted(
            [v for v in scored if v['type'] == 'restaurant'],
            key=lambda x: x['score'], reverse=True
        )[:top_k_per_type]

        attractions = sorted(
            [v for v in scored if v['type'] == 'attraction'],
            key=lambda x: x['score'], reverse=True
        )[:top_k_per_type]

        print(f"Top hotels      : {len(hotels)}")
        print(f"Top restaurants : {len(restaurants)}")
        print(f"Top attractions : {len(attractions)}")

        return {
            'hotels':      hotels,
            'restaurants': restaurants,
            'attractions': attractions
        }

    def _score_venues(
        self,
        venues: list,
        preferences: dict
    ) -> list:
        """Score all venues against user preferences"""

        # Build texts
        venue_texts = [_build_venue_text(v) for v in venues]
        user_text   = _build_user_text(preferences)

        # ── Feature 1: TF-IDF similarity ──
        tfidf_scores = self._tfidf_scores(venue_texts, user_text)

        # ── Feature 2: Semantic embedding similarity ──
        embed_scores = self._embedding_scores(venue_texts, user_text)

        # ── Feature 3: Sentiment scores (from Day 1) ──
        sentiment_raw = np.array([
            float(v.sentiment_score or 0.0) for v in venues
        ])
        # Normalize from [-1,1] to [0,1]
        sentiment_scores = (sentiment_raw + 1) / 2

        # ── Feature 4: Rating scores ──
        rating_raw = np.array([
            float(v.rating or 0.0) for v in venues
        ])
        # Normalize from [0,5] to [0,1]
        rating_scores = rating_raw / 5.0

        # ── Feature 5: Price match scores ──
        user_budget = preferences.get('budget', 2)
        price_scores = np.array([
            _price_match_score(v.price_level, user_budget)
            for v in venues
        ])

        # ── Dietary filter ──
        user_dietary = preferences.get('dietary', [])
        dietary_scores = np.array([
            _dietary_match(v, user_dietary) for v in venues
        ])

        # ── Combine all features ──
        final_scores = (
            WEIGHTS['tfidf']     * tfidf_scores +
            WEIGHTS['embedding'] * embed_scores +
            WEIGHTS['sentiment'] * sentiment_scores +
            WEIGHTS['rating']    * rating_scores +
            WEIGHTS['price']     * price_scores
        ) * dietary_scores  # dietary acts as a multiplier

        # Build result list
        results = []
        for i, venue in enumerate(venues):
            results.append({
                'venue_id':   venue.venue_id,
                'name':       venue.name,
                'type':       venue.type,
                'city':       venue.city,
                'country':    venue.country,
                'latitude':   venue.latitude,
                'longitude':  venue.longitude,
                'rating':     venue.rating,
                'price_level': venue.price_level,
                'address':    venue.address,
                'categories': venue.categories,
                'cuisines':   venue.cuisines,
                'sentiment_score': venue.sentiment_score,
                'sentiment_label': venue.sentiment_label,
                'score':      float(final_scores[i]),
                'score_breakdown': {
                    'tfidf':     round(float(tfidf_scores[i]), 3),
                    'embedding': round(float(embed_scores[i]), 3),
                    'sentiment': round(float(sentiment_scores[i]), 3),
                    'rating':    round(float(rating_scores[i]), 3),
                    'price':     round(float(price_scores[i]), 3),
                }
            })

        return results

    def _tfidf_scores(
        self,
        venue_texts: list,
        user_text: str
    ) -> np.ndarray:
        """Compute TF-IDF cosine similarity"""
        try:
            all_texts = venue_texts + [user_text]
            vectorizer = TfidfVectorizer(
                max_features=5000,
                stop_words='english',
                ngram_range=(1, 2)
            )
            tfidf_matrix = vectorizer.fit_transform(all_texts)
            venue_matrix = tfidf_matrix[:-1]
            user_vector  = tfidf_matrix[-1]
            scores = cosine_similarity(user_vector, venue_matrix)[0]
            return scores
        except Exception as e:
            print(f"TF-IDF error: {e}")
            return np.zeros(len(venue_texts))

    def _embedding_scores(
        self,
        venue_texts: list,
        user_text: str
    ) -> np.ndarray:
        """Compute semantic similarity using fine-tuned model"""
        try:
            # Encode in batches for speed
            venue_embeddings = _embed_model.encode(
                venue_texts,
                batch_size=64,
                show_progress_bar=False
            )
            user_embedding = _embed_model.encode([user_text])[0]

            scores = cosine_similarity(
                [user_embedding],
                venue_embeddings
            )[0]
            return scores
        except Exception as e:
            print(f"Embedding error: {e}")
            return np.zeros(len(venue_texts))


# ─────────────────────────────────────────────
# Singleton instance
# ─────────────────────────────────────────────
recommendation_model = RecommendationModel()
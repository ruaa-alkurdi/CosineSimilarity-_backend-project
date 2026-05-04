"""
NLP Preference Extractor
Extracts structured travel preferences from free text input.
Uses keyword matching + fine-tuned sentence transformer for semantic matching.
"""
import os
from sentence_transformers import SentenceTransformer, util

# ─────────────────────────────────────────────
# Load fine-tuned model
# ─────────────────────────────────────────────
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))),
    'saved_models', 'guidora-travel-transformer'
)

try:
    _model = SentenceTransformer(MODEL_PATH)
    print("Loaded fine-tuned model successfully")
except Exception as e:
    print(f"Fine-tuned model not found, using base model: {e}")
    _model = SentenceTransformer("all-MiniLM-L6-v2")


# ─────────────────────────────────────────────
# DATA: Cities and Countries
# ─────────────────────────────────────────────

CITY_TO_COUNTRY = {
    # Jordan
    "amman": "Jordan", "aqaba": "Jordan", "petra": "Jordan",
    "wadi musa": "Jordan", "jerash": "Jordan", "madaba": "Jordan",
    "wadi rum": "Jordan", "irbid": "Jordan", "ajlun": "Jordan",
    # Egypt
    "cairo": "Egypt", "alexandria": "Egypt", "luxor": "Egypt",
    "hurghada": "Egypt", "sharm el sheikh": "Egypt", "dahab": "Egypt",
    "aswan": "Egypt", "marsa alam": "Egypt",
    # Turkey
    "istanbul": "Turkiye", "ankara": "Turkiye", "antalya": "Turkiye",
    "cappadocia": "Turkiye", "bodrum": "Turkiye", "izmir": "Turkiye",
    "trabzon": "Turkiye", "marmaris": "Turkiye", "fethiye": "Turkiye",
    # UAE
    "dubai": "United Arab Emirates", "abu dhabi": "United Arab Emirates",
    "sharjah": "United Arab Emirates", "ajman": "United Arab Emirates",
    # Saudi Arabia
    "riyadh": "Saudi Arabia", "jeddah": "Saudi Arabia",
    "mecca": "Saudi Arabia", "medina": "Saudi Arabia",
    "alula": "Saudi Arabia", "taif": "Saudi Arabia",
    # Lebanon
    "beirut": "Lebanon", "byblos": "Lebanon", "jounieh": "Lebanon",
    # Morocco
    "marrakech": "Morocco", "fez": "Morocco", "casablanca": "Morocco",
    "tangier": "Morocco", "chefchaouen": "Morocco", "rabat": "Morocco",
    # Qatar
    "doha": "Qatar", "lusail": "Qatar",
    # France
    "paris": "France", "nice": "France", "lyon": "France",
    "marseille": "France", "bordeaux": "France", "strasbourg": "France",
    # Italy
    "rome": "Italy", "milan": "Italy", "florence": "Italy",
    "venice": "Italy", "naples": "Italy", "amalfi": "Italy",
    # Spain
    "barcelona": "Spain", "madrid": "Spain", "seville": "Spain",
    "granada": "Spain", "valencia": "Spain", "malaga": "Spain",
    # Greece
    "athens": "Greece", "mykonos": "Greece", "santorini": "Greece",
    "rhodes": "Greece", "corfu": "Greece", "thessaloniki": "Greece",
    # Japan
    "tokyo": "Japan", "kyoto": "Japan", "osaka": "Japan",
    "hiroshima": "Japan", "nara": "Japan", "sapporo": "Japan",
    # Thailand
    "bangkok": "Thailand", "chiang mai": "Thailand", "phuket": "Thailand",
    "pattaya": "Thailand", "krabi": "Thailand",
    # USA
    "new york": "United States", "new york city": "United States",
    "las vegas": "United States", "miami": "United States",
    "los angeles": "United States", "chicago": "United States",
    "san francisco": "United States", "washington dc": "United States",
    # Germany
    "berlin": "Germany", "munich": "Germany", "hamburg": "Germany",
    "cologne": "Germany", "frankfurt": "Germany",
    # Netherlands
    "amsterdam": "The Netherlands", "rotterdam": "The Netherlands",
    # South Korea
    "seoul": "South Korea", "busan": "South Korea", "jeju": "South Korea",
    # Malaysia
    "kuala lumpur": "Malaysia", "penang": "Malaysia",
    # Canada
    "toronto": "Canada", "vancouver": "Canada", "montreal": "Canada",
}

COUNTRY_TO_REGION = {
    "Jordan": "Arab Countries",
    "Egypt": "Arab Countries",
    "Saudi Arabia": "Arab Countries",
    "Lebanon": "Arab Countries",
    "Morocco": "Arab Countries",
    "Qatar": "Arab Countries",
    "United Arab Emirates": "Arab Countries",
    "France": "European Countries",
    "Germany": "European Countries",
    "Italy": "European Countries",
    "Spain": "European Countries",
    "Greece": "European Countries",
    "The Netherlands": "European Countries",
    "Turkiye": "European Countries",
    "Japan": "Asian Countries",
    "Thailand": "Asian Countries",
    "Malaysia": "Asian Countries",
    "South Korea": "Asian Countries",
    "United States": "North America Countries",
    "Canada": "North America Countries",
}

# ─────────────────────────────────────────────
# Budget keywords
# ─────────────────────────────────────────────

BUDGET_KEYWORDS = {
    4: ["luxury", "luxurious", "5 star", "five star",
        "finest", "exclusive", "lavish", "extravagant",
        "treat ourselves", "splurge"],
    3: ["expensive", "upscale", "high end", "high-end",
        "nice", "fancy", "premium"],
    2: ["moderate", "mid range", "reasonable", "average",
        "mid-range", "normal", "standard"],
    1: ["cheap", "budget", "affordable", "inexpensive",
        "low cost", "economical", "backpacker"],
}

# ─────────────────────────────────────────────
# Attraction type keywords
# ─────────────────────────────────────────────

ATTRACTION_KEYWORDS = {
    "Museums": ["museum", "gallery", "exhibit", "art",
                "historical", "artefact", "collection"],
    "Nature & Parks": ["nature", "park", "garden", "forest",
                       "green", "trees", "botanical"],
    "Outdoor Activities": ["outdoor", "hiking", "trekking", "adventure",
                           "climb", "cycling", "sports", "active"],
    "Sights & Landmarks": ["landmark", "monument", "famous",
                            "iconic", "sightseeing", "architecture"],
    "Food & Drink": ["food", "eat", "drink", "cuisine",
                     "culinary", "gastronomy", "tasting"],
    "Shopping": ["shopping", "market", "bazaar", "souk",
                 "mall", "shop", "buy"],
    "Nightlife": ["nightlife", "bar", "club", "night",
                  "party", "entertainment", "dance"],
    "Spas & Wellness": ["spa", "wellness", "relax", "massage",
                        "hammam", "bath", "rejuvenate"],
    "Tours": ["tour", "guided", "walk", "explore", "discover"],
    "Boat Tours & Water Sports": ["boat", "water", "sea", "ocean",
                                   "diving", "snorkel", "swim", "beach"],
    "Zoos & Aquariums": ["zoo", "aquarium", "animals", "wildlife", "safari"],
    "Concerts & Shows": ["concert", "show", "music", "performance",
                          "theatre", "theater", "opera"],
}

# ─────────────────────────────────────────────
# Dietary keywords
# ─────────────────────────────────────────────

DIETARY_KEYWORDS = {
    "Halal": ["halal", "muslim", "islamic"],
    "Vegetarian friendly": ["vegetarian", "veggie", "no meat",
                             "plant based", "plant-based"],
    "Vegan options": ["vegan", "no animal", "dairy free", "dairy-free"],
    "Gluten free options": ["gluten free", "gluten-free", "celiac"],
    "Kosher": ["kosher", "jewish"],
}

# ─────────────────────────────────────────────
# Vibe descriptions for semantic matching
# ─────────────────────────────────────────────

VIBE_DESCRIPTIONS = {
    "romantic":  "romantic couple anniversary love honeymoon intimate dinner date",
    "adventure": "adventure exciting thrilling outdoor active sports explore",
    "cultural":  "cultural historical educational traditional heritage museum",
    "relaxing":  "relaxing peaceful calm quiet serene wellness spa rest",
    "family":    "family children kids friendly fun activities together",
    "luxury":    "luxury premium exclusive finest lavish upscale",
    "budget":    "cheap affordable backpacker budget economical save money",
}

# Pre-compute vibe embeddings once at startup
_vibe_embeddings = None


def _get_vibe_embeddings():
    global _vibe_embeddings
    if _vibe_embeddings is None:
        _vibe_embeddings = {
            vibe: _model.encode(desc, convert_to_tensor=True)
            for vibe, desc in VIBE_DESCRIPTIONS.items()
        }
    return _vibe_embeddings


# ─────────────────────────────────────────────
# EXTRACTION FUNCTIONS
# ─────────────────────────────────────────────

def extract_city(text: str) -> dict:
    """Extract city from text using keyword matching"""
    text_lower = text.lower()
    # Try longer city names first
    sorted_cities = sorted(CITY_TO_COUNTRY.keys(), key=len, reverse=True)

    for city in sorted_cities:
        if city in text_lower:
            country = CITY_TO_COUNTRY[city]
            region = COUNTRY_TO_REGION.get(country, "")
            return {
                "city": city.title(),
                "country": country,
                "region": region,
                "found": True
            }

    return {"city": None, "country": None, "region": None, "found": False}


def extract_budget(text: str) -> dict:
    """Extract budget level from text"""
    text_lower = text.lower()
    labels = {
        1: "Cheap ($)",
        2: "Moderate ($$)",
        3: "Expensive ($$$)",
        4: "Luxury ($$$$)"
    }

    for level, keywords in BUDGET_KEYWORDS.items():
        for keyword in keywords:
            if keyword in text_lower:
                return {
                    "budget": level,
                    "budget_label": labels[level],
                    "found": True
                }

    return {"budget": 2, "budget_label": "Moderate ($$)", "found": False}


def extract_attractions(text: str) -> list:
    """Extract attraction types from text"""
    text_lower = text.lower()
    found = []

    for attraction_type, keywords in ATTRACTION_KEYWORDS.items():
        for keyword in keywords:
            if keyword in text_lower:
                if attraction_type not in found:
                    found.append(attraction_type)
                break

    return found


def extract_dietary(text: str) -> list:
    """Extract dietary restrictions from text"""
    text_lower = text.lower()
    found = []

    for dietary_type, keywords in DIETARY_KEYWORDS.items():
        for keyword in keywords:
            if keyword in text_lower:
                if dietary_type not in found:
                    found.append(dietary_type)
                break

    return found


def extract_vibe(text: str) -> str:
    """
    Detect travel vibe using keyword matching first,
    then fine-tuned model as fallback.
    """
    text_lower = text.lower()

    # Direct keyword matching first (fast + accurate)
    vibe_keywords = {
        "romantic":  ["romantic", "romance", "couple", "honeymoon",
                      "anniversary", "date", "intimate", "love"],
        "adventure": ["adventure", "adventurous", "thrilling", "exciting",
                      "extreme", "adrenaline", "challenge"],
        "cultural":  ["cultural", "culture", "historical", "history",
                      "heritage", "traditional", "museum", "ancient"],
        "relaxing":  ["relax", "relaxing", "peaceful", "calm", "quiet",
                      "chill", "unwind", "serene", "rest"],
        "family":    ["family", "kids", "children", "child",
                      "family friendly", "with my kids"],
        "luxury":    ["luxury", "luxurious", "exclusive", "lavish",
                      "premium", "finest", "5 star", "five star"],
        "budget":    ["budget", "cheap", "affordable", "backpacker",
                      "economical", "low cost"],
    }

    for vibe, keywords in vibe_keywords.items():
        for keyword in keywords:
            if keyword in text_lower:
                return vibe

    # Fallback: use fine-tuned model for semantic detection
    text_embedding = _model.encode(text, convert_to_tensor=True)
    vibe_embeddings = _get_vibe_embeddings()

    best_vibe = "general"
    best_score = -1

    for vibe, vibe_emb in vibe_embeddings.items():
        score = util.cos_sim(text_embedding, vibe_emb).item()
        if score > best_score:
            best_score = score
            best_vibe = vibe

    return best_vibe if best_score > 0.3 else "general"


def extract_preferences(text: str) -> dict:
    """
    Main function: extract ALL preferences from free text.
    Returns same structure as the old static chat.
    """
    city_result   = extract_city(text)
    budget_result = extract_budget(text)
    attractions   = extract_attractions(text)
    dietary       = extract_dietary(text)
    vibe          = extract_vibe(text)

    return {
        "city":              city_result["city"],
        "country":           city_result["country"],
        "region":            city_result["region"],
        "city_found":        city_result["found"],
        "budget":            budget_result["budget"],
        "budget_label":      budget_result["budget_label"],
        "attractions":       attractions,
        "dietary":           dietary,
        "vibe":              vibe,
        "extraction_method": "nlp",
        "original_text":     text,
    }


def format_confirmation(prefs: dict) -> str:
    """
    Generate a natural confirmation message from extracted preferences.
    Bot uses this to confirm what it understood.
    """
    parts = []

    if prefs.get("city"):
        parts.append(f"City: {prefs['city']}, {prefs.get('country', '')}")

    if prefs.get("budget_label"):
        parts.append(f"Budget: {prefs['budget_label']}")

    if prefs.get("attractions"):
        parts.append(f"Interests: {', '.join(prefs['attractions'])}")

    if prefs.get("dietary"):
        parts.append(f"Dietary: {', '.join(prefs['dietary'])}")

    if prefs.get("vibe") and prefs["vibe"] != "general":
        parts.append(f"Vibe: {prefs['vibe'].capitalize()}")

    if not parts:
        return (
            "I could not understand your preferences clearly. "
            "Could you tell me which city you would like to visit?"
        )

    confirmation = "Here is what I understood:\n" + "\n".join(parts)
    confirmation += (
        "\n\nShall I generate your personalized itinerary? "
        "Or would you like to change anything?"
    )
    return confirmation
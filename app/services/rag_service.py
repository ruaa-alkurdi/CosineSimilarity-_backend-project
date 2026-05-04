"""
RAG Service - Loads venue data into ChromaDB and handles semantic search
"""
import chromadb
from sentence_transformers import SentenceTransformer
from sqlalchemy.orm import Session
from app.models.venue import Venue

# Initialize ChromaDB (stores data locally in a folder)
chroma_client = chromadb.PersistentClient(path="./data/chromadb")

# This model converts text into "meanings" (vectors)
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

def get_or_create_collection():
    """Get or create the venues collection in ChromaDB"""
    return chroma_client.get_or_create_collection(name="venues")

def venue_to_text(venue: Venue) -> str:
    """Convert a venue object into a descriptive text string"""
    parts = [
        f"Name: {venue.name}",
        f"Type: {venue.type}",
        f"City: {venue.city}",
        f"Country: {venue.country}",
        f"Rating: {venue.rating}",
    ]
    if venue.description and venue.description != "No description available for this attraction.":
        parts.append(f"Description: {venue.description}")
    if venue.categories:
        parts.append(f"Categories: {', '.join(venue.categories)}")
    if venue.cuisines:
        parts.append(f"Cuisines: {', '.join(venue.cuisines)}")
    if venue.dietary_restrictions:
        parts.append(f"Dietary options: {', '.join(venue.dietary_restrictions)}")
    if venue.amenities:
        parts.append(f"Amenities: {', '.join(venue.amenities[:10])}")
    return " | ".join(parts)

def load_venues_into_chromadb(db: Session, batch_size: int = 500):
    """
    Load all venues from SQLite into ChromaDB.
    Only needs to run ONCE (or when data changes).
    """
    collection = get_or_create_collection()

    # Check if already loaded
    existing = collection.count()
    if existing > 0:
        print(f"ChromaDB already has {existing} venues. Skipping load.")
        return existing

    print("Loading venues into ChromaDB...")
    venues = db.query(Venue).all()
    total = len(venues)
    print(f"Found {total} venues to load")

    # Process in batches
    for i in range(0, total, batch_size):
        batch = venues[i:i + batch_size]

        ids = [v.venue_id for v in batch]
        texts = [venue_to_text(v) for v in batch]
        embeddings = embedding_model.encode(texts).tolist()
        metadatas = [
            {
                "name": v.name or "",
                "type": v.type or "",
                "city": v.city or "",
                "country": v.country or "",
                "rating": float(v.rating) if v.rating else 0.0,
                "venue_id": v.venue_id or ""
            }
            for v in batch
        ]

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        print(f"  Loaded {min(i + batch_size, total)}/{total} venues...")

    print(f"Done! {total} venues loaded into ChromaDB.")
    return total


def search_venues(query: str, city: str = None, n_results: int = 5) -> list:
    """
    Search ChromaDB for venues relevant to the query.
    Returns a list of matching venue texts.
    """
    collection = get_or_create_collection()

    if collection.count() == 0:
        return []

    # Build filter
    where = None
    if city:
        where = {"city": {"$eq": city}}

    # Convert query to embedding and search
    query_embedding = embedding_model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(n_results, collection.count()),
        where=where
    )

    documents = results.get("documents", [[]])[0]
    return documents
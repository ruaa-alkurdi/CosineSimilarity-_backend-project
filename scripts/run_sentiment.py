"""
Run this ONCE to add sentiment scores to all venues.
Usage: python scripts/run_sentiment.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.database import SessionLocal, create_tables
from app.ml.sentiment_analyzer import run_sentiment_on_all_venues

if __name__ == "__main__":
    print("Creating new columns if needed...")
    create_tables()  # adds sentiment_score and sentiment_label columns

    db = SessionLocal()
    try:
        results = run_sentiment_on_all_venues(db)
        print(f"Done! {sum(results.values()):,} venues processed.")
    except Exception as e:
        print(f"Error: {e}")
        db.rollback()
    finally:
        db.close()
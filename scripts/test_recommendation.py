import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.database import SessionLocal
from app.ml.recommendation_model import recommendation_model

db = SessionLocal()

preferences = {
    'city': 'Amman',
    'country': 'Jordan',
    'budget': 2,
    'attractions': ['Museums', 'Sights & Landmarks'],
    'dietary': ['Halal'],
    'vibe': 'cultural'
}

results = recommendation_model.get_recommendations(
    db, preferences, top_k_per_type=3
)

print("\n" + "=" * 60)
print("TOP HOTELS")
print("=" * 60)
for v in results['hotels']:
    print(f"  {v['name']} | score={v['score']:.3f} | "
          f"sentiment={v['sentiment_label']} | rating={v['rating']}")

print("\n" + "=" * 60)
print("TOP RESTAURANTS")
print("=" * 60)
for v in results['restaurants']:
    print(f"  {v['name']} | score={v['score']:.3f} | "
          f"sentiment={v['sentiment_label']} | rating={v['rating']}")

print("\n" + "=" * 60)
print("TOP ATTRACTIONS")
print("=" * 60)
for v in results['attractions']:
    print(f"  {v['name']} | score={v['score']:.3f} | "
          f"sentiment={v['sentiment_label']} | rating={v['rating']}")

db.close()
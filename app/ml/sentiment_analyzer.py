"""
Sentiment Analysis on venue review tags using VADER
VADER = Valence Aware Dictionary and sEntiment Reasoner
Designed specifically for short social text
"""
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sqlalchemy.orm import Session
from app.models.venue import Venue

analyzer = SentimentIntensityAnalyzer()


def analyze_text(text: str) -> dict:
    """Analyze sentiment of any text string"""
    if not text or str(text).strip() in ('', 'nan', 'None', 'null'):
        return {'compound': 0.0, 'label': 'neutral'}

    scores = analyzer.polarity_scores(str(text))
    compound = scores['compound']

    if compound >= 0.05:
        label = 'positive'
    elif compound <= -0.05:
        label = 'negative'
    else:
        label = 'neutral'

    return {
        'compound': round(compound, 4),
        'label': label
    }


def analyze_venue(venue: Venue) -> dict:
    """
    Analyze a venue using review_tags + description.
    review_tags is most important — real user words.
    """
    texts = []

    # Priority 1: review tags (real user language)
    if venue.review_tags and str(venue.review_tags) not in (
        'No review tags available', 'nan', 'None', 'null', ''
    ):
        texts.append(str(venue.review_tags))

    # Priority 2: description (first 300 chars)
    if venue.description and str(venue.description) not in (
        'No description available for this attraction.',
        'No description available.',
        'nan', 'None', 'null', ''
    ):
        texts.append(str(venue.description)[:300])

    if not texts:
        return {'compound': 0.0, 'label': 'neutral'}

    combined = ' '.join(texts)
    return analyze_text(combined)


def run_sentiment_on_all_venues(db: Session) -> dict:
    """
    Run sentiment analysis on ALL 36,901 venues.
    Saves sentiment_score and sentiment_label to each venue.
    Run ONCE using the script.
    """
    print("=" * 60)
    print("GUIDORA — Sentiment Analysis Pipeline")
    print("=" * 60)

    venues = db.query(Venue).all()
    total = len(venues)
    print(f"Total venues to process: {total:,}\n")

    counts = {'positive': 0, 'negative': 0, 'neutral': 0}

    for i, venue in enumerate(venues):
        result = analyze_venue(venue)

        venue.sentiment_score = result['compound']
        venue.sentiment_label = result['label']
        counts[result['label']] += 1

        # Commit in batches of 1000
        if (i + 1) % 1000 == 0:
            db.commit()
            pct = (i + 1) / total * 100
            print(f"  ✓ Processed {i+1:,}/{total:,} ({pct:.0f}%)")

    db.commit()

    print(f"\n{'=' * 60}")
    print("RESULTS")
    print(f"{'=' * 60}")
    print(f"  Positive : {counts['positive']:,} ({counts['positive']/total*100:.1f}%)")
    print(f"  Neutral  : {counts['neutral']:,}  ({counts['neutral']/total*100:.1f}%)")
    print(f"  Negative : {counts['negative']:,} ({counts['negative']/total*100:.1f}%)")
    print(f"{'=' * 60}")
    print("✅ Sentiment scores saved to database!\n")

    return counts
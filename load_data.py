"""
Load CSV data into the database
Reads the cleaned CSV files and populates the venues table
"""
import pandas as pd
import json
import ast
from sqlalchemy.orm import Session
from app.core.database import SessionLocal, create_tables, engine
from app.models import Venue
import os


def safe_json_parse(value):
    """Safely parse JSON strings or Python list/dict literals"""
    try:
        if pd.isna(value):
            return None
    except:
        pass

    if value in ("No review tags available", "Dietary restrictions not specified.", "Dishes not specified."):
        return None

    try:
        if isinstance(value, (dict, list)):
            return value

        if isinstance(value, str):
            try:
                return ast.literal_eval(value)
            except:
                pass
            try:
                return json.loads(value)
            except:
                pass
    except:
        pass

    return None


def safe_float(value):
    """Safely convert to float, return None if invalid"""
    try:
        if pd.isna(value):
            return None
        return float(value)
    except:
        return None


def safe_int(value):
    """Safely convert to integer, return None if invalid"""
    try:
        if pd.isna(value):
            return None
        return int(value)
    except:
        return None


def safe_str(value):
    """Safely convert to string, return None if NaN"""
    try:
        if pd.isna(value):
            return None
        return str(value)
    except:
        return str(value)


def price_level_to_int(price_str):
    """Convert price level string to integer (1-4)"""
    try:
        if pd.isna(price_str):
            return None
    except:
        pass

    price_str = str(price_str).strip()

    if price_str == '$' or price_str == '1':
        return 1
    elif price_str == '$$' or price_str == '2':
        return 2
    elif price_str == '$$$' or price_str == '3':
        return 3
    elif price_str == '$$$$' or price_str == '4':
        return 4
    else:
        return None


def load_attractions(db: Session, csv_path: str):
    """Load attractions from CSV"""
    print(f"\n Loading attractions from {csv_path}...")

    df = pd.read_csv(csv_path)
    print(f"Found {len(df)} attractions in CSV")

    count = 0
    skipped = 0
    for idx, row in df.iterrows():
        try:
            venue = Venue(
                venue_id=safe_str(row.get('attraction_id')),
                type='attraction',
                name=safe_str(row.get('name')),
                latitude=safe_float(row.get('latitude')),
                longitude=safe_float(row.get('longitude')),
                address=safe_str(row.get('address')),
                city=safe_str(row.get('addressObj/city')),
                country=safe_str(row.get('addressObj/country')),
                rating=safe_float(row.get('rating')),
                number_of_reviews=safe_int(row.get('numberOfReviews')),
                review_tags=safe_str(row.get('reviewTags')),
                price_level=None,
                description=safe_str(row.get('description')),
                categories=safe_json_parse(row.get('subtype')),
                subcategories=safe_json_parse(row.get('subcategories')),
                phone=safe_str(row.get('phone'))
            )

            db.add(venue)
            db.flush()  # test insert before committing
            count += 1

            if count % 1000 == 0:
                db.commit()
                print(f"  ✓ Loaded {count} attractions...")

        except Exception as e:
            db.rollback()
            skipped += 1
            if skipped <= 3:  # only print first 3 skips to avoid spam
                print(f"  ✗ Skipping row {idx}: duplicate or bad data")
            continue

    db.commit()
    print(f" Loaded {count} attractions | Skipped {skipped} duplicates")
    return count


def load_restaurants(db: Session, csv_path: str):
    """Load restaurants from CSV"""
    print(f"\n Loading restaurants from {csv_path}...")

    df = pd.read_csv(csv_path)
    print(f"Found {len(df)} restaurants in CSV")

    count = 0
    skipped = 0
    for idx, row in df.iterrows():
        try:
            venue = Venue(
                venue_id=safe_str(row.get('restaurant_id')),
                type='restaurant',
                name=safe_str(row.get('name')),
                latitude=safe_float(row.get('latitude')),
                longitude=safe_float(row.get('longitude')),
                address=safe_str(row.get('address')),
                city=safe_str(row.get('addressObj/city')),
                country=safe_str(row.get('addressObj/country')),
                rating=safe_float(row.get('rating')),
                number_of_reviews=safe_int(row.get('numberOfReviews')),
                review_tags=safe_str(row.get('reviewTags')),
                price_level=price_level_to_int(row.get('priceLevel')),
                description=safe_str(row.get('description')),
                cuisines=safe_json_parse(row.get('cuisines')),
                dietary_restrictions=safe_json_parse(row.get('dietaryRestrictions')),
                features=safe_json_parse(row.get('features')),
                subcategories=safe_json_parse(row.get('subcategories')),
                phone=safe_str(row.get('phone'))
            )

            db.add(venue)
            db.flush()
            count += 1

            if count % 1000 == 0:
                db.commit()
                print(f"  ✓ Loaded {count} restaurants...")

        except Exception as e:
            db.rollback()
            skipped += 1
            if skipped <= 3:
                print(f"  ✗ Skipping row {idx}: duplicate or bad data")
            continue

    db.commit()
    print(f" Loaded {count} restaurants | Skipped {skipped} duplicates")
    return count


def load_hotels(db: Session, csv_path: str):
    """Load hotels from CSV"""
    print(f"\n Loading hotels from {csv_path}...")

    df = pd.read_csv(csv_path)
    print(f"Found {len(df)} hotels in CSV")

    count = 0
    skipped = 0
    for idx, row in df.iterrows():
        try:
            venue = Venue(
                venue_id=safe_str(row.get('hotel_id')),
                type='hotel',
                name=safe_str(row.get('name')),
                latitude=safe_float(row.get('latitude')),
                longitude=safe_float(row.get('longitude')),
                address=safe_str(row.get('address')),
                city=safe_str(row.get('addressObj/city')),
                country=safe_str(row.get('addressObj/country')),
                rating=safe_float(row.get('rating')),
                number_of_reviews=safe_int(row.get('numberOfReviews')),
                review_tags=safe_str(row.get('reviewTags')),
                price_level=price_level_to_int(row.get('priceLevel')),
                description=safe_str(row.get('description')),
                amenities=safe_json_parse(row.get('amenities')),
                hotel_class=safe_float(row.get('hotelClass')),
                subcategories=safe_json_parse(row.get('subcategories')),
                phone=safe_str(row.get('phone'))
            )

            db.add(venue)
            db.flush()
            count += 1

            if count % 1000 == 0:
                db.commit()
                print(f"  ✓ Loaded {count} hotels...")

        except Exception as e:
            db.rollback()
            skipped += 1
            if skipped <= 3:
                print(f"  ✗ Skipping row {idx}: duplicate or bad data")
            continue

    db.commit()
    print(f" Loaded {count} hotels | Skipped {skipped} duplicates")
    return count


def main():
    """Main function to load all data"""
    print("=" * 60)
    print(" GUIDORA - Database Loading Script")
    print("=" * 60)

    print("\n Creating database tables...")
    create_tables()

    db = SessionLocal()

    try:
        data_dir = "data"
        attractions_csv = os.path.join(data_dir, "ALL_attractions_cleaned.csv")
        restaurants_csv = os.path.join(data_dir, "ALL_restaurants_cleaned.csv")
        hotels_csv = os.path.join(data_dir, "ALL_hotels_cleaned.csv")

        for file_path in [attractions_csv, restaurants_csv, hotels_csv]:
            if not os.path.exists(file_path):
                print(f" Error: File not found: {file_path}")
                return

        total_attractions = load_attractions(db, attractions_csv)
        total_restaurants = load_restaurants(db, restaurants_csv)
        total_hotels = load_hotels(db, hotels_csv)

        print("\n" + "=" * 60)
        print(" LOADING SUMMARY")
        print("=" * 60)
        print(f" Attractions:  {total_attractions:,}")
        print(f" Restaurants:  {total_restaurants:,}")
        print(f" Hotels:       {total_hotels:,}")
        print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        print(f" TOTAL VENUES: {total_attractions + total_restaurants + total_hotels:,}")
        print("=" * 60)
        print("\n Database loading complete!")

    except Exception as e:
        print(f"\n Error during loading: {e}")
        db.rollback()

    finally:
        db.close()


if __name__ == "__main__":
    main()
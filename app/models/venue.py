"""
Venue Model - Stores all attractions, restaurants, and hotels
"""
from sqlalchemy import Column, Integer, String, Float, Text, JSON
from app.core.base import Base


class Venue(Base):
    """
    Unified table for all venue types (attractions, restaurants, hotels)
    """
    __tablename__ = "venues"
    
    # Primary Key
    id = Column(Integer, primary_key=True, index=True)  #creates DB indexes for faster search/filtering (city/country/type/name)
    
    # Unique identifier from CSV (e.g., "Jordan_ATTR_00123")
    venue_id = Column(String(50), unique=True, nullable=False, index=True)
    
    # Type: 'attraction', 'restaurant', or 'hotel'
    type = Column(String(20), nullable=False, index=True)
    
    # Basic Information
    name = Column(String(255), nullable=False, index=True)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    address = Column(Text)
    city = Column(String(100), nullable=False, index=True)
    country = Column(String(100), nullable=False, index=True)
    
    # Rating & Reviews
    rating = Column(Float, index=True)
    number_of_reviews = Column(Integer)
    review_tags = Column(Text)  # Stored as JSON string or text
    
    # Price Information
    price_level = Column(Integer, index=True)  # 1, 2, 3, 4 (Cheap to Luxury)
    #price_range = Column(String(50))  # e.g., "$100-$200" for hotels
    
    # Description
    description = Column(Text)
    
    # Type-Specific Fields (stored as JSON for flexibility)
    # For attractions: categories, subcategories
    # For restaurants: cuisines, dietary_restrictions, features
    # For hotels: amenities, hotel_class
    categories = Column(JSON)  # List of categories
    cuisines = Column(JSON)  # List of cuisines (restaurants)
    dietary_restrictions = Column(JSON)  # List like ['Halal', 'Vegan']
    amenities = Column(JSON)  # List of amenities (hotels)
    features = Column(JSON)  # Additional features
    
    # Contact
    phone = Column(String(50))
    
    
    # Additional metadata
    hotel_class = Column(Float)  # Star rating for hotels
    subcategories = Column(JSON)  # Subcategories
    
    
    ##need to add sentiment score and label for each venue (attraction/restaurant/hotel) to be used in recommendation algorithm
    sentiment_score = Column(Float, default=0.0)
    sentiment_label = Column(String(20), default='neutral')


    def __repr__(self): 
        return f"<Venue(id={self.id}, type={self.type}, name={self.name}, city={self.city})>"
    
    
    def to_dict(self):  #Builds a clean response object depending on venue type (attraction/restaurant/hotel)
    # Base fields that ALL venues have
        base_dict = {
        "venue_id": self.venue_id,
        "type": self.type,
        "name": self.name,
        "latitude": self.latitude,
        "longitude": self.longitude,
        "address": self.address,
        "city": self.city,
        "country": self.country,
        "rating": self.rating,
        "number_of_reviews": self.number_of_reviews,
        "price_level": self.price_level,
        "description": self.description,
        "phone": self.phone,
    }
    
    # Add type-specific fields only if they're not None
        if self.type == "attraction":
         if self.categories:
            base_dict["categories"] = self.categories
         if self.subcategories:
            base_dict["subcategories"] = self.subcategories
    
        elif self.type == "restaurant":
         if self.cuisines:
            base_dict["cuisines"] = self.cuisines
         if self.dietary_restrictions:
            base_dict["dietary_restrictions"] = self.dietary_restrictions
         if self.features:
            base_dict["features"] = self.features
    
        elif self.type == "hotel":
         if self.amenities:
            base_dict["amenities"] = self.amenities
         if self.hotel_class:
            base_dict["hotel_class"] = self.hotel_class
    
        return base_dict
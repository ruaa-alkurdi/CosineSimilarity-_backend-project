"""
Configuration settings for Guidora Backend
Loads environment variables from .env file
"""
from pydantic_settings import BaseSettings  #BaseSettings is a class from the pydantic library that allows us to define application settings and load them from environment variables or a .env file.
from functools import lru_cache  #lru_cache is a decorator that caches the results of a function based on its arguments, improving performance by avoiding redundant calculations. 


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # App Info
    app_name: str = "Guidora Backend"
    debug: bool = True
    
    # Database
    database_url: str = "sqlite:///./data/guidora.db"
    
    # Google Maps API
    google_maps_api_key: str = ""
    
    # Groq API for Llama 3.1 (FREE - 30 requests/min)
    groq_api_key: str = ""
    llm_model: str = "llama-3.1-8b-instant" 

    # JWT (JSON Web Tokens) for authentication
    jwt_secret_key: str  
    jwt_algorithm: str = "HS256"
    jwt_access_token_exp_minutes: int = 10080  # 7 days
    
    model_config = {
        "env_file": ".env",
        "case_sensitive": False,
        "extra": "ignore"
}


#Cache the settings instance to avoid reloading from environment variables on every call
## If this function is called again with the same inputs, don’t run it again — just return the saved result.
def get_settings():
    """Return cached settings instance each time"""
    return Settings()

"""
LRU = Least Recently Used
this is means:
Python keeps a memory of function results
If memory gets full, it removes the least recently used result

"""

# Example usage:
if __name__ == "__main__":
    settings = get_settings()
    print(f"App Name: {settings.app_name}")
    print(f"Database: {settings.database_url}")
    print(f"JWT Secret: {settings.jwt_secret_key[:10]}...")
    print(f"Debug Mode: {settings.debug}")
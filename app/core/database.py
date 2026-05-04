"""
Database connection and session management
"""
from sqlalchemy import create_engine  #create_engine provides Connection between the application and the database.
from sqlalchemy.orm import sessionmaker, Session #Sessionmaker is a factory for creating new Session objects, which are used to interact with the database, use to query, insert, update, and delete records in the database.
from app.core.config import get_settings  #get_settings is a function that retrieves the application settings, including the database URL, from .env file.
from app.core.base import Base  #Base is the declarative base class that all SQLAlchemy models inherit from. It keeps track of all the models and their corresponding tables, allowing us to create the tables in the database using Base.metadata.create_all().

settings = get_settings()

# Create database engine
engine = create_engine(
    settings.database_url,
    connect_args={
        "check_same_thread": False,
        "timeout": 30  # Increase timeout to handle longer queries
    }
)

# Create session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)  #autocommit=False means that changes to the database will not be automatically committed after each operation, allowing for better control over transactions. 

#autoflush=False means that changes to the database will not be automatically flushed (sent) to the database until explicitly committed, which can improve performance in certain scenarios.
#bind=engine means linking the Session to the Engine we created. 


def create_tables():
    """Create all tables in the database"""
    Base.metadata.create_all(bind=engine) #Base.metadata.create_all() is a method that creates all tables defined in the SQLAlchemy models (which inherit from Base) in the database specified by the engine.
    print("Database tables created successfully!")


def get_db() -> Session:  #get_db is a dependency function that provides a database session to FastAPI endpoints. It creates a new session using SessionLocal, yields it for use in the endpoint, and ensures that the session is closed after the request is completed, preventing resource leaks.
    """
    Dependency function to get database session
    Use this in FastAPI endpoints
    """
    db = SessionLocal()
    try:
        yield db  #Yield was used instead of return because the FastAPI dependency system supports generator functions.
    finally:
        db.close()


# For testing purposes
if __name__ == "__main__":
    print(f"Creating database at: {settings.database_url}")
    create_tables()
    print("Database setup complete!")
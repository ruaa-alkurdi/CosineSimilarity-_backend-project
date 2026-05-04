"""
Guidora Backend - Main FastAPI Application
This is the entry point of our backend server
"""
import sys  
import os  

# Add backend directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.database import create_tables, SessionLocal
from app.services.rag_service import load_venues_into_chromadb
# Import routers
from app.api import chat, itinerary, auth, user, ask


# Create FastAPI app
app = FastAPI(
    title="Guidora API",
    description="AI-powered travel itinerary generator with authentication",
    version="2.0.0"
)

# Allow Flutter app to communicate with backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create database tables on startup (using database.py)
#create_tables()

# Register API routes
app.include_router(auth.router)
app.include_router(chat.router, prefix="/api/chat", tags=["Chat"])
app.include_router(itinerary.router, prefix="/api/itinerary", tags=["Itinerary"])
app.include_router(user.router)
app.include_router(ask.router)


@app.get("/")
def root():
    return {
        "message": "Welcome to Guidora API!",
        "status": "running",
        "version": "2.0.0",
        "features": {
            "authentication": "enabled",
            "chat": "enabled",
            "itinerary": "enabled"
        },
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "auth": "/api/auth",
            "chat": "/api/chat",
            "itinerary": "/api/itinerary"
        }
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "database": "connected",
        "authentication": "enabled"
    }


@app.on_event("startup")
def startup_event():
    create_tables()
    db = SessionLocal()
    try:
        load_venues_into_chromadb(db)
    finally:
        db.close()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
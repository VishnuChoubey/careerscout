from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer
from contextlib import asynccontextmanager
import logging

from api.routes import jobs, auth, alerts, rag, analytics
from api.models.database import connect_to_mongodb, close_mongodb_connection
from rag.vector_store import initialize_qdrant

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/token")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting up JobSpy Microservices...")
    await connect_to_mongodb()
    await initialize_qdrant()
    logger.info("All services initialized successfully")
    
    yield
    
    # Shutdown
    logger.info("Shutting down...")
    await close_mongodb_connection()

app = FastAPI(
    title="JobSpy API",
    description="AI-Powered Job Search Microservices Platform",
    version="1.0.0",
    lifespan=lifespan
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(auth.router, prefix="/auth", tags=["authentication"])
app.include_router(jobs.router, prefix="/jobs", tags=["jobs"])
app.include_router(alerts.router, prefix="/alerts", tags=["alerts"])
app.include_router(rag.router, prefix="/rag", tags=["rag"])
app.include_router(analytics.router, prefix="/analytics", tags=["analytics"])

@app.get("/")
async def root():
    return {
        "message": "Welcome to JobSpy API",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": [
            "/auth - Authentication endpoints",
            "/jobs - Job search and management",
            "/alerts - Job alert system",
            "/rag - AI-powered job search",
            "/analytics - Dashboard and insights"
        ]
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "jobspy-api"}

# In your main.py lifespan
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting up JobSpy Microservices...")
    
    # Initialize databases
    await connect_to_mongodb()
    await initialize_qdrant()
    
    # Initialize AI models
    await ai_model_manager.initialize_models()
    await ai_model_manager.warm_up_models()
    
    logger.info("All services initialized successfully")
    
    yield
    
    # Shutdown
    logger.info("Shutting down...")
    await close_mongodb_connection()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
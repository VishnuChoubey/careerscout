from motor.motor_asyncio import AsyncIOMotorClient
from pydantic import BaseSettings
import os
from typing import Optional

class Settings(BaseSettings):
    mongodb_url: str = os.getenv("MONGODB_URL", "mongodb://localhost:27017")
    database_name: str = os.getenv("DATABASE_NAME", "jobspy")
    
    class Config:
        env_file = ".env"

settings = Settings()

class Database:
    client: Optional[AsyncIOMotorClient] = None
    db = None

database = Database()

async def connect_to_mongodb():
    """Connect to MongoDB"""
    try:
        database.client = AsyncIOMotorClient(settings.mongodb_url)
        database.db = database.client[settings.database_name]
        print("✅ Connected to MongoDB")
        
        # Create indexes
        await create_indexes()
        
    except Exception as e:
        print(f"❌ Error connecting to MongoDB: {e}")
        raise

async def create_indexes():
    """Create necessary indexes"""
    if database.db:
        # Jobs collection indexes
        await database.db["jobs"].create_index([("title", "text"), ("description", "text")])
        await database.db["jobs"].create_index([("company", 1)])
        await database.db["jobs"].create_index([("location", 1)])
        await database.db["jobs"].create_index([("posted_date", -1)])
        await database.db["jobs"].create_index([("status", 1)])
        
        # Users collection indexes
        await database.db["users"].create_index([("username", 1)], unique=True)
        await database.db["users"].create_index([("email", 1)], unique=True)
        
        # Alerts collection indexes
        await database.db["alerts"].create_index([("user_id", 1)])
        await database.db["alerts"].create_index([("active", 1)])
        
        print("✅ Database indexes created")

async def close_mongodb_connection():
    """Close MongoDB connection"""
    if database.client:
        database.client.close()
        print("✅ MongoDB connection closed")

async def get_database():
    """Get database instance"""
    if database.db is None:
        await connect_to_mongodb()
    return database.db
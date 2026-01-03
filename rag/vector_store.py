from qdrant_client import QdrantClient, models
from qdrant_client.http.models import Distance, VectorParams
from typing import List, Dict, Any, Optional
import numpy as np
import logging
import os

from rag.embeddings import get_embeddings

logger = logging.getLogger(__name__)

class VectorStore:
    def __init__(self):
        self.client = None
        self.collection_name = "job_descriptions"
        self.embedding_dim = 384  # all-MiniLM-L6-v2 dimension
    
    async def initialize(self):
        """Initialize Qdrant client and collection"""
        try:
            self.client = QdrantClient(
                url=os.getenv("QDRANT_URL", "http://localhost:6333"),
                timeout=60
            )
            
            # Check if collection exists
            collections = self.client.get_collections().collections
            collection_names = [c.name for c in collections]
            
            if self.collection_name not in collection_names:
                # Create collection
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.embedding_dim,
                        distance=Distance.COSINE
                    )
                )
                logger.info(f"Created collection: {self.collection_name}")
            
            logger.info("✅ Vector store initialized")
            
        except Exception as e:
            logger.error(f"❌ Error initializing vector store: {e}")
            raise
    
    async def add_job(self, job_data: Dict[str, Any], job_id: str):
        """Add job to vector store"""
        try:
            # Create embedding
            text = f"{job_data['title']} {job_data['description']}"
            embedding = await get_embeddings(text)
            
            # Prepare payload
            payload = {
                "job_id": job_id,
                "title": job_data["title"],
                "company": job_data["company"],
                "location": job_data["location"],
                "job_type": job_data.get("job_type", ""),
                "experience_level": job_data.get("experience_level", ""),
                "tags": job_data.get("ai_tags", []),
                "source": job_data.get("source", "")
            }
            
            # Upsert to Qdrant
            self.client.upsert(
                collection_name=self.collection_name,
                points=[
                    models.PointStruct(
                        id=job_id,
                        vector=embedding,
                        payload=payload
                    )
                ]
            )
            
            logger.info(f"✅ Job {job_id} added to vector store")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error adding job to vector store: {e}")
            return False
    
    async def search_similar_jobs(
        self, 
        query: str, 
        limit: int = 10,
        filters: Optional[Dict] = None
    ) -> List[Dict]:
        """Search for similar jobs using semantic search"""
        try:
            # Create query embedding
            query_embedding = await get_embeddings(query)
            
            # Build filter
            qdrant_filter = None
            if filters:
                must_conditions = []
                
                if filters.get("location"):
                    must_conditions.append(
                        models.FieldCondition(
                            key="location",
                            match=models.MatchValue(value=filters["location"])
                        )
                    )
                
                if filters.get("job_type"):
                    must_conditions.append(
                        models.FieldCondition(
                            key="job_type",
                            match=models.MatchValue(value=filters["job_type"])
                        )
                    )
                
                if must_conditions:
                    qdrant_filter = models.Filter(must=must_conditions)
            
            # Search in Qdrant
            search_result = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                query_filter=qdrant_filter,
                limit=limit
            )
            
            # Format results
            results = []
            for hit in search_result:
                results.append({
                    "job_id": hit.payload["job_id"],
                    "title": hit.payload["title"],
                    "company": hit.payload["company"],
                    "location": hit.payload["location"],
                    "score": hit.score,
                    "payload": hit.payload
                })
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Error searching vector store: {e}")
            return []
    
    async def delete_job(self, job_id: str):
        """Delete job from vector store"""
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.PointIdsList(
                    points=[job_id]
                )
            )
            logger.info(f"✅ Job {job_id} deleted from vector store")
            return True
        except Exception as e:
            logger.error(f"❌ Error deleting job from vector store: {e}")
            return False

# Global instance
vector_store = VectorStore()

async def initialize_qdrant():
    """Initialize Qdrant vector store"""
    await vector_store.initialize()

async def add_job_to_vector_store(job_data: Dict[str, Any], job_id: str):
    """Helper function to add job to vector store"""
    return await vector_store.add_job(job_data, job_id)
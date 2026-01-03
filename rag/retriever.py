import logging
from typing import List, Dict, Any, Optional
from qdrant_client.http.models import Filter, FieldCondition, MatchValue
import numpy as np

from rag.vector_store import VectorStore
from rag.embeddings import get_embeddings
from api.models.database import get_database

logger = logging.getLogger(__name__)

class RAGRetriever:
    def __init__(self):
        self.vector_store = VectorStore()
        self.top_k = 5
        self.score_threshold = 0.7
    
    async def retrieve_relevant_jobs(
        self, 
        query: str, 
        filters: Optional[Dict] = None,
        top_k: Optional[int] = None
    ) -> List[Dict]:
        """
        Retrieve relevant jobs using semantic search
        """
        try:
            k = top_k or self.top_k
            
            # Search in vector store
            similar_jobs = await self.vector_store.search_similar_jobs(
                query=query,
                limit=k * 2,  # Get more for filtering
                filters=filters
            )
            
            # Filter by score threshold
            filtered_jobs = [
                job for job in similar_jobs 
                if job["score"] >= self.score_threshold
            ]
            
            # Get full job details from database
            enriched_jobs = await self._enrich_jobs_with_details(
                filtered_jobs[:k]
            )
            
            return enriched_jobs
            
        except Exception as e:
            logger.error(f"❌ Error retrieving jobs: {e}")
            return []
    
    async def _enrich_jobs_with_details(self, jobs: List[Dict]) -> List[Dict]:
        """Enrich jobs with full details from database"""
        if not jobs:
            return []
        
        try:
            db = await get_database()
            job_ids = [job["job_id"] for job in jobs]
            
            # Fetch full job details
            cursor = db["jobs"].find({"_id": {"$in": job_ids}})
            job_details = await cursor.to_list(length=len(job_ids))
            
            # Create mapping
            job_map = {str(job["_id"]): job for job in job_details}
            
            # Enrich with similarity scores
            enriched_jobs = []
            for job in jobs:
                job_id = job["job_id"]
                if job_id in job_map:
                    enriched = {
                        **job_map[job_id],
                        "similarity_score": job["score"],
                        "vector_search_metadata": job.get("payload", {})
                    }
                    enriched_jobs.append(enriched)
            
            # Sort by similarity score
            enriched_jobs.sort(key=lambda x: x.get("similarity_score", 0), reverse=True)
            
            return enriched_jobs
            
        except Exception as e:
            logger.error(f"❌ Error enriching jobs: {e}")
            return jobs
    
    async def hybrid_search(
        self, 
        query: str, 
        keyword_filters: Optional[Dict] = None,
        semantic_weight: float = 0.7
    ) -> List[Dict]:
        """
        Hybrid search combining keyword and semantic search
        """
        try:
            # Semantic search
            semantic_results = await self.retrieve_relevant_jobs(query)
            
            # Keyword search (if filters provided)
            keyword_results = []
            if keyword_filters:
                keyword_results = await self._keyword_search(keyword_filters)
            
            # Combine results
            combined_results = self._combine_results(
                semantic_results, 
                keyword_results, 
                semantic_weight
            )
            
            return combined_results[:self.top_k]
            
        except Exception as e:
            logger.error(f"❌ Error in hybrid search: {e}")
            return []
    
    async def _keyword_search(self, filters: Dict) -> List[Dict]:
        """Keyword-based search"""
        try:
            db = await get_database()
            
            # Build MongoDB query
            mongo_query = {"status": "active"}
            
            if "keywords" in filters:
                mongo_query["$text"] = {"$search": " ".join(filters["keywords"])}
            
            if "location" in filters:
                mongo_query["location"] = {"$regex": filters["location"], "$options": "i"}
            
            if "job_type" in filters:
                mongo_query["job_type"] = filters["job_type"]
            
            if "experience_level" in filters:
                mongo_query["experience_level"] = filters["experience_level"]
            
            if "remote_ok" in filters:
                mongo_query["remote_ok"] = filters["remote_ok"]
            
            # Execute query
            cursor = db["jobs"].find(mongo_query).limit(self.top_k * 2)
            jobs = await cursor.to_list(length=self.top_k * 2)
            
            return jobs
            
        except Exception as e:
            logger.error(f"❌ Error in keyword search: {e}")
            return []
    
    def _combine_results(
        self, 
        semantic_results: List[Dict], 
        keyword_results: List[Dict],
        semantic_weight: float
    ) -> List[Dict]:
        """Combine semantic and keyword search results"""
        # Create scoring dictionaries
        semantic_scores = {}
        for job in semantic_results:
            job_id = str(job.get("_id", ""))
            if job_id:
                semantic_scores[job_id] = job.get("similarity_score", 0.5)
        
        keyword_scores = {}
        for job in keyword_results:
            job_id = str(job.get("_id", ""))
            if job_id:
                keyword_scores[job_id] = 1.0  # Full score for keyword match
        
        # Combine all unique jobs
        all_jobs = {}
        for job in semantic_results + keyword_results:
            job_id = str(job.get("_id", ""))
            if job_id and job_id not in all_jobs:
                all_jobs[job_id] = job
        
        # Calculate combined scores
        scored_jobs = []
        for job_id, job in all_jobs.items():
            semantic_score = semantic_scores.get(job_id, 0)
            keyword_score = keyword_scores.get(job_id, 0)
            
            # Weighted combination
            combined_score = (
                semantic_weight * semantic_score + 
                (1 - semantic_weight) * keyword_score
            )
            
            scored_jobs.append({
                **job,
                "combined_score": combined_score
            })
        
        # Sort by combined score
        scored_jobs.sort(key=lambda x: x.get("combined_score", 0), reverse=True)
        
        return scored_jobs
    
    async def find_similar_jobs(self, job_id: str, limit: int = 5) -> List[Dict]:
        """Find jobs similar to a given job"""
        try:
            db = await get_database()
            
            # Get the target job
            target_job = await db["jobs"].find_one({"_id": job_id})
            if not target_job:
                return []
            
            # Create query from job description
            query_text = f"{target_job['title']} {target_job['description']}"
            
            # Exclude the target job from results
            filters = {"job_id": {"$ne": job_id}}
            
            # Retrieve similar jobs
            similar_jobs = await self.retrieve_relevant_jobs(
                query=query_text,
                filters=filters,
                top_k=limit
            )
            
            return similar_jobs
            
        except Exception as e:
            logger.error(f"❌ Error finding similar jobs: {e}")
            return []

# Global instance
rag_retriever = RAGRetriever()
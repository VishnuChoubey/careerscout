import numpy as np
from typing import List, Dict, Any, Optional
import logging
from datetime import datetime, timedelta
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

from api.models.database import get_database
from rag.embeddings import get_embeddings

logger = logging.getLogger(__name__)

class JobRecommender:
    def __init__(self):
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        self.user_profiles = {}
    
    async def recommend_jobs_for_user(
        self, 
        user_id: str, 
        limit: int = 10,
        consider_history: bool = True
    ) -> List[Dict]:
        """
        Recommend jobs for a specific user
        """
        try:
            db = await get_database()
            
            # Get user preferences and history
            user = await db["users"].find_one({"_id": user_id})
            if not user:
                return []
            
            preferences = user.get("preferences", {})
            
            # Get user's job applications/interactions
            user_jobs = []
            if consider_history:
                user_jobs = await self._get_user_job_history(user_id)
            
            # Build user profile
            user_profile = await self._build_user_profile(
                preferences, 
                user_jobs
            )
            
            # Find matching jobs
            recommended_jobs = await self._find_matching_jobs(
                user_profile, 
                limit
            )
            
            # Apply diversity to recommendations
            diverse_recommendations = self._ensure_diversity(
                recommended_jobs, 
                limit
            )
            
            return diverse_recommendations
            
        except Exception as e:
            logger.error(f"❌ Error recommending jobs for user {user_id}: {e}")
            return []
    
    async def _get_user_job_history(self, user_id: str) -> List[Dict]:
        """Get user's job interaction history"""
        db = await get_database()
        
        # In production, you would have an applications/interactions collection
        # For now, we'll use a simplified approach
        return []
    
    async def _build_user_profile(
        self, 
        preferences: Dict, 
        user_jobs: List[Dict]
    ) -> Dict:
        """Build user profile from preferences and history"""
        profile = {
            "preferred_locations": preferences.get("locations", []),
            "preferred_job_types": preferences.get("job_types", []),
            "preferred_experience_levels": preferences.get("experience_levels", []),
            "skills": preferences.get("skills", []),
            "salary_min": preferences.get("salary_min"),
            "salary_max": preferences.get("salary_max"),
            "remote_preference": preferences.get("remote_preference", "any"),
            "industry_preferences": preferences.get("industries", [])
        }
        
        # Extract interests from job history
        if user_jobs:
            profile["historical_interests"] = await self._extract_interests_from_history(user_jobs)
        
        return profile
    
    async def _extract_interests_from_history(self, user_jobs: List[Dict]) -> List[str]:
        """Extract interests from user's job history"""
        if not user_jobs:
            return []
        
        # Combine all job descriptions
        all_text = " ".join([
            f"{job.get('title', '')} {job.get('description', '')}" 
            for job in user_jobs
        ])
        
        # Get embedding for the combined text
        embedding = await get_embeddings(all_text)
        
        # Extract top keywords using TF-IDF
        from sklearn.feature_extraction.text import CountVectorizer
        
        texts = [job.get('description', '') for job in user_jobs]
        vectorizer = CountVectorizer(max_features=20, stop_words='english')
        try:
            X = vectorizer.fit_transform(texts)
            feature_names = vectorizer.get_feature_names_out()
            
            # Get most common terms
            word_counts = X.sum(axis=0).A1
            top_indices = word_counts.argsort()[-10:][::-1]
            top_terms = [feature_names[i] for i in top_indices]
            
            return top_terms
        except:
            return []
    
    async def _find_matching_jobs(
        self, 
        user_profile: Dict, 
        limit: int
    ) -> List[Dict]:
        """Find jobs matching user profile"""
        db = await get_database()
        
        # Build query based on user profile
        query = {"status": "active"}
        
        # Location filter
        if user_profile.get("preferred_locations"):
            query["location"] = {
                "$in": user_profile["preferred_locations"]
            }
        
        # Job type filter
        if user_profile.get("preferred_job_types"):
            query["job_type"] = {
                "$in": user_profile["preferred_job_types"]
            }
        
        # Experience level filter
        if user_profile.get("preferred_experience_levels"):
            query["experience_level"] = {
                "$in": user_profile["preferred_experience_levels"]
            }
        
        # Remote preference
        remote_pref = user_profile.get("remote_preference")
        if remote_pref == "remote_only":
            query["remote_ok"] = True
        elif remote_pref == "onsite_only":
            query["remote_ok"] = False
        
        # Salary filter
        salary_min = user_profile.get("salary_min")
        salary_max = user_profile.get("salary_max")
        if salary_min or salary_max:
            salary_query = {}
            if salary_min:
                salary_query["$gte"] = salary_min
            if salary_max:
                salary_query["$lte"] = salary_max
            
            # Check both salary_min and salary_max fields
            query["$or"] = [
                {"salary_min": salary_query},
                {"salary_max": salary_query}
            ]
        
        # Get jobs
        cursor = db["jobs"].find(query).limit(limit * 3)  # Get more for scoring
        jobs = await cursor.to_list(length=limit * 3)
        
        if not jobs:
            return []
        
        # Score and rank jobs
        scored_jobs = []
        for job in jobs:
            score = await self._calculate_job_score(job, user_profile)
            scored_jobs.append({
                **job,
                "match_score": score
            })
        
        # Sort by score
        scored_jobs.sort(key=lambda x: x.get("match_score", 0), reverse=True)
        
        return scored_jobs[:limit]
    
    async def _calculate_job_score(self, job: Dict, user_profile: Dict) -> float:
        """Calculate match score between job and user profile"""
        score = 0.0
        weights = {
            "location": 0.3,
            "job_type": 0.2,
            "experience": 0.15,
            "salary": 0.2,
            "skills": 0.15
        }
        
        # Location match
        job_location = job.get("location", "").lower()
        preferred_locations = [loc.lower() for loc in user_profile.get("preferred_locations", [])]
        
        if preferred_locations:
            if any(pref_loc in job_location for pref_loc in preferred_locations):
                score += weights["location"]
            elif job.get("remote_ok", False):
                score += weights["location"] * 0.5
        
        # Job type match
        job_type = job.get("job_type", "").lower()
        preferred_types = [t.lower() for t in user_profile.get("preferred_job_types", [])]
        
        if preferred_types and job_type in preferred_types:
            score += weights["job_type"]
        
        # Experience level match
        exp_level = job.get("experience_level", "").lower()
        preferred_levels = [lvl.lower() for lvl in user_profile.get("preferred_experience_levels", [])]
        
        if preferred_levels and exp_level in preferred_levels:
            score += weights["experience"]
        
        # Salary match
        salary_min = job.get("salary_min")
        salary_max = job.get("salary_max")
        user_salary_min = user_profile.get("salary_min")
        user_salary_max = user_profile.get("salary_max")
        
        if salary_min and user_salary_max:
            if salary_min <= user_salary_max:
                score += weights["salary"]
        elif salary_max and user_salary_min:
            if salary_max >= user_salary_min:
                score += weights["salary"]
        
        # Skills match
        job_tags = job.get("ai_tags", [])
        user_skills = user_profile.get("skills", [])
        
        if user_skills and job_tags:
            common_skills = set(user_skills) & set(job_tags)
            if common_skills:
                score += weights["skills"] * (len(common_skills) / len(user_skills))
        
        return min(score, 1.0)
    
    def _ensure_diversity(self, jobs: List[Dict], limit: int) -> List[Dict]:
        """Ensure diversity in recommendations"""
        if len(jobs) <= limit:
            return jobs
        
        # Group by company to avoid too many from same company
        companies = {}
        diverse_jobs = []
        
        for job in jobs:
            company = job.get("company", "")
            
            # Limit to 2 jobs per company
            if companies.get(company, 0) < 2:
                diverse_jobs.append(job)
                companies[company] = companies.get(company, 0) + 1
            
            if len(diverse_jobs) >= limit:
                break
        
        # If we don't have enough diverse jobs, add more
        if len(diverse_jobs) < limit:
            remaining = [j for j in jobs if j not in diverse_jobs]
            diverse_jobs.extend(remaining[:limit - len(diverse_jobs)])
        
        return diverse_jobs
    
    async def get_trending_jobs(
        self, 
        days: int = 7, 
        limit: int = 10
    ) -> List[Dict]:
        """Get trending jobs based on recent activity"""
        db = await get_database()
        
        cutoff_date = datetime.utcnow() - timedelta(days=days)
        
        # Get jobs posted recently
        query = {
            "posted_date": {"$gte": cutoff_date},
            "status": "active"
        }
        
        cursor = db["jobs"].find(query).sort("posted_date", -1).limit(limit * 2)
        recent_jobs = await cursor.to_list(length=limit * 2)
        
        if not recent_jobs:
            return []
        
        # Score by recency and other factors
        scored_jobs = []
        for job in recent_jobs:
            score = self._calculate_trending_score(job)
            scored_jobs.append({
                **job,
                "trending_score": score
            })
        
        # Sort by trending score
        scored_jobs.sort(key=lambda x: x.get("trending_score", 0), reverse=True)
        
        return scored_jobs[:limit]
    
    def _calculate_trending_score(self, job: Dict) -> float:
        """Calculate trending score for a job"""
        score = 0.0
        
        # Recency (0-0.4 points)
        posted_date = job.get("posted_date")
        if isinstance(posted_date, datetime):
            hours_ago = (datetime.utcnow() - posted_date).total_seconds() / 3600
            
            if hours_ago < 24:
                score += 0.4
            elif hours_ago < 72:
                score += 0.3
            elif hours_ago < 168:
                score += 0.2
            else:
                score += 0.1
        
        # Salary attractiveness (0-0.3 points)
        salary_min = job.get("salary_min")
        salary_max = job.get("salary_max")
        
        if salary_min and salary_max:
            avg_salary = (salary_min + salary_max) / 2
            if avg_salary > 150000:
                score += 0.3
            elif avg_salary > 100000:
                score += 0.2
            elif avg_salary > 70000:
                score += 0.1
        
        # Company reputation (0-0.2 points)
        company = job.get("company", "").lower()
        top_companies = ["google", "microsoft", "amazon", "apple", "meta", "netflix"]
        
        if any(top_company in company for top_company in top_companies):
            score += 0.2
        
        # Remote option (0-0.1 points)
        if job.get("remote_ok", False):
            score += 0.1
        
        return min(score, 1.0)

# Global instance
job_recommender = JobRecommender()
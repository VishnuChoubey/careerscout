import logging
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

from api.models.database import get_database

logger = logging.getLogger(__name__)

class DashboardManager:
    def __init__(self):
        self.cache_duration = timedelta(hours=1)
        self.cache = {}
    
    async def get_admin_dashboard(self) -> Dict[str, Any]:
        """
        Get admin dashboard statistics
        """
        try:
            db = await get_database()
            now = datetime.utcnow()
            
            # Check cache
            cache_key = f"admin_dashboard_{now.strftime('%Y%m%d%H')}"
            if cache_key in self.cache:
                cached_data, cached_time = self.cache[cache_key]
                if now - cached_time < self.cache_duration:
                    return cached_data
            
            # Calculate statistics
            stats = await self._calculate_admin_stats(db, now)
            
            # Cache results
            self.cache[cache_key] = (stats, now)
            
            return stats
            
        except Exception as e:
            logger.error(f"❌ Error getting admin dashboard: {e}")
            return self._get_empty_stats()
    
    async def get_user_dashboard(self, user_id: str) -> Dict[str, Any]:
        """
        Get user dashboard statistics
        """
        try:
            db = await get_database()
            
            # User-specific stats
            user_stats = await self._calculate_user_stats(db, user_id)
            
            # General market stats (cached)
            market_stats = await self._get_market_stats(db)
            
            # Recommendations
            recommendations = await self._generate_user_recommendations(db, user_id)
            
            return {
                "user_stats": user_stats,
                "market_stats": market_stats,
                "recommendations": recommendations,
                "last_updated": datetime.utcnow().isoformat()
            }
            
        except Exception as e:
            logger.error(f"❌ Error getting user dashboard: {e}")
            return self._get_empty_user_stats()
    
    async def _calculate_admin_stats(self, db, now: datetime) -> Dict[str, Any]:
        """Calculate admin statistics"""
        # Total counts
        total_jobs = await db["jobs"].count_documents({})
        active_jobs = await db["jobs"].count_documents({"status": "active"})
        total_users = await db["users"].count_documents({})
        active_alerts = await db["alerts"].count_documents({"active": True})
        
        # Daily metrics
        today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        jobs_today = await db["jobs"].count_documents({
            "posted_date": {"$gte": today_start}
        })
        
        # Weekly growth
        week_ago = now - timedelta(days=7)
        jobs_this_week = await db["jobs"].count_documents({
            "posted_date": {"$gte": week_ago}
        })
        jobs_last_week = await db["jobs"].count_documents({
            "posted_date": {"$gte": week_ago - timedelta(days=7), "$lt": week_ago}
        })
        
        weekly_growth = 0
        if jobs_last_week > 0:
            weekly_growth = ((jobs_this_week - jobs_last_week) / jobs_last_week) * 100
        
        # Top sources
        pipeline = [
            {"$group": {"_id": "$source", "count": {"$sum": 1}}},
            {"$sort": {"count": -1}},
            {"$limit": 5}
        ]
        top_sources = await db["jobs"].aggregate(pipeline).to_list(length=5)
        
        # System health
        system_health = await self._check_system_health(db)
        
        return {
            "overview": {
                "total_jobs": total_jobs,
                "active_jobs": active_jobs,
                "total_users": total_users,
                "active_alerts": active_alerts
            },
            "daily_metrics": {
                "jobs_added_today": jobs_today,
                "weekly_growth_percentage": round(weekly_growth, 1)
            },
            "sources": {
                "top_sources": top_sources,
                "source_distribution": await self._get_source_distribution(db)
            },
            "system_health": system_health,
            "trends": await self._get_recent_trends(db, now)
        }
    
    async def _calculate_user_stats(self, db, user_id: str) -> Dict[str, Any]:
        """Calculate user-specific statistics"""
        # User alerts
        user_alerts = await db["alerts"].count_documents({"user_id": user_id})
        active_user_alerts = await db["alerts"].count_documents({
            "user_id": user_id,
            "active": True
        })
        
        # Get user preferences
        user = await db["users"].find_one({"_id": user_id})
        preferences = user.get("preferences", {}) if user else {}
        
        # Recommended jobs count
        from ai.recommender import job_recommender
        recommended_jobs = await job_recommender.recommend_jobs_for_user(user_id, limit=5)
        
        # Application stats (simulated - in production would have actual data)
        application_stats = {
            "applied": 0,
            "interviewed": 0,
            "offered": 0,
            "rejected": 0
        }
        
        return {
            "alerts": {
                "total": user_alerts,
                "active": active_user_alerts
            },
            "preferences": preferences,
            "recommendations_count": len(recommended_jobs),
            "application_stats": application_stats,
            "saved_searches": await self._get_user_saved_searches(db, user_id)
        }
    
    async def _get_market_stats(self, db) -> Dict[str, Any]:
        """Get general market statistics"""
        now = datetime.utcnow()
        
        # Cache key
        cache_key = f"market_stats_{now.strftime('%Y%m%d%H')}"
        if cache_key in self.cache:
            cached_data, cached_time = self.cache[cache_key]
            if now - cached_time < timedelta(minutes=30):
                return cached_data
        
        # Recent jobs
        day_ago = now - timedelta(days=1)
        week_ago = now - timedelta(days=7)
        
        jobs_today = await db["jobs"].count_documents({
            "posted_date": {"$gte": day_ago}
        })
        
        jobs_week = await db["jobs"].count_documents({
            "posted_date": {"$gte": week_ago}
        })
        
        # Salary stats
        salary_pipeline = [
            {"$match": {"salary_min": {"$ne": None}, "status": "active"}},
            {"$group": {
                "_id": None,
                "avg_salary": {"$avg": "$salary_min"},
                "median_salary": {"$median": {"input": "$salary_min", "method": "approximate"}},
                "max_salary": {"$max": "$salary_min"}
            }}
        ]
        salary_stats = await db["jobs"].aggregate(salary_pipeline).to_list(length=1)
        
        # Remote jobs percentage
        remote_pipeline = [
            {"$match": {"status": "active", "posted_date": {"$gte": week_ago}}},
            {"$group": {
                "_id": None,
                "total": {"$sum": 1},
                "remote": {"$sum": {"$cond": [{"$eq": ["$remote_ok", True]}, 1, 0]}}
            }}
        ]
        remote_stats = await db["jobs"].aggregate(remote_pipeline).to_list(length=1)
        
        remote_percentage = 0
        if remote_stats and remote_stats[0]["total"] > 0:
            remote_percentage = (remote_stats[0]["remote"] / remote_stats[0]["total"]) * 100
        
        # Top skills
        skills_pipeline = [
            {"$match": {"status": "active", "posted_date": {"$gte": week_ago}}},
            {"$unwind": "$ai_tags"},
            {"$group": {"_id": "$ai_tags", "count": {"$sum": 1}}},
            {"$sort": {"count": -1}},
            {"$limit": 10}
        ]
        top_skills = await db["jobs"].aggregate(skills_pipeline).to_list(length=10)
        
        stats = {
            "jobs_today": jobs_today,
            "jobs_this_week": jobs_week,
            "salary_stats": salary_stats[0] if salary_stats else {},
            "remote_percentage": round(remote_percentage, 1),
            "top_skills": top_skills,
            "market_health": await self._calculate_market_health_index(db, week_ago)
        }
        
        # Cache results
        self.cache[cache_key] = (stats, now)
        
        return stats
    
    async def _generate_user_recommendations(self, db, user_id: str) -> List[str]:
        """Generate personalized recommendations for user"""
        recommendations = []
        
        # Get user data
        user = await db["users"].find_one({"_id": user_id})
        if not user:
            return ["Complete your profile to get personalized recommendations"]
        
        preferences = user.get("preferences", {})
        
        # Check profile completeness
        if not preferences.get("skills"):
            recommendations.append("Add your skills to get better job matches")
        
        if not preferences.get("locations"):
            recommendations.append("Specify preferred locations for targeted job alerts")
        
        if not preferences.get("job_types"):
            recommendations.append("Define your preferred job types (full-time, remote, etc.)")
        
        # Check for saved searches/alerts
        user_alerts = await db["alerts"].count_documents({"user_id": user_id})
        if user_alerts == 0:
            recommendations.append("Set up job alerts to get notified about new opportunities")
        
        # Skill gap analysis
        if preferences.get("skills"):
            from ai.recommender import job_recommender
            trending_jobs = await job_recommender.get_trending_jobs(days=7, limit=5)
            
            if trending_jobs:
                trending_skills = set()
                for job in trending_jobs:
                    trending_skills.update(job.get("ai_tags", []))
                
                user_skills = set(preferences.get("skills", []))
                missing_skills = trending_skills - user_skills
                
                if missing_skills:
                    recommendations.append(f"Consider learning these trending skills: {', '.join(list(missing_skills)[:3])}")
        
        # If no specific recommendations, add general ones
        if not recommendations:
            recommendations = [
                "Check out trending jobs in your field",
                "Update your profile regularly for better matches",
                "Use our AI search for specific job queries"
            ]
        
        return recommendations[:5]
    
    async def _check_system_health(self, db) -> Dict[str, Any]:
        """Check system health status"""
        health = {
            "status": "healthy",
            "components": {},
            "issues": []
        }
        
        try:
            # Check database connection
            await db.command("ping")
            health["components"]["database"] = "healthy"
        except:
            health["components"]["database"] = "unhealthy"
            health["issues"].append("Database connection issue")
            health["status"] = "degraded"
        
        # Check job count (ensure we have data)
        job_count = await db["jobs"].count_documents({})
        if job_count == 0:
            health["issues"].append("No jobs in database")
            health["status"] = "degraded"
        
        # Check recent activity
        recent_jobs = await db["jobs"].count_documents({
            "posted_date": {"$gte": datetime.utcnow() - timedelta(hours=24)}
        })
        health["components"]["recent_activity"] = f"{recent_jobs} jobs in last 24h"
        
        if recent_jobs == 0:
            health["issues"].append("No recent job postings")
        
        return health
    
    async def _get_source_distribution(self, db) -> List[Dict]:
        """Get job source distribution"""
        pipeline = [
            {"$group": {"_id": "$source", "count": {"$sum": 1}}},
            {"$project": {
                "source": "$_id",
                "count": 1,
                "percentage": {
                    "$multiply": [
                        {"$divide": ["$count", {"$sum": "$count"}]},
                        100
                    ]
                }
            }},
            {"$sort": {"count": -1}}
        ]
        
        results = await db["jobs"].aggregate(pipeline).to_list(length=10)
        return results
    
    async def _get_recent_trends(self, db, now: datetime) -> Dict[str, Any]:
        """Get recent trends"""
        week_ago = now - timedelta(days=7)
        
        # Daily trend
        daily_pipeline = [
            {"$match": {"posted_date": {"$gte": week_ago}}},
            {"$group": {
                "_id": {"$dateToString": {"format": "%Y-%m-%d", "date": "$posted_date"}},
                "count": {"$sum": 1}
            }},
            {"$sort": {"_id": 1}}
        ]
        daily_trend = await db["jobs"].aggregate(daily_pipeline).to_list(length=7)
        
        # Top growing skills
        skills_pipeline = [
            {"$match": {"posted_date": {"$gte": week_ago}}},
            {"$unwind": "$ai_tags"},
            {"$group": {"_id": "$ai_tags", "count": {"$sum": 1}}},
            {"$sort": {"count": -1}},
            {"$limit": 5}
        ]
        top_skills = await db["jobs"].aggregate(skills_pipeline).to_list(length=5)
        
        return {
            "daily_trend": daily_trend,
            "top_growing_skills": top_skills,
            "peak_hours": await self._get_peak_posting_hours(db, week_ago)
        }
    
    async def _get_peak_posting_hours(self, db, since: datetime) -> List[Dict]:
        """Get peak job posting hours"""
        pipeline = [
            {"$match": {"posted_date": {"$gte": since}}},
            {"$group": {
                "_id": {"$hour": "$posted_date"},
                "count": {"$sum": 1}
            }},
            {"$sort": {"count": -1}},
            {"$limit": 5}
        ]
        
        results = await db["jobs"].aggregate(pipeline).to_list(length=5)
        return results
    
    async def _get_user_saved_searches(self, db, user_id: str) -> List[Dict]:
        """Get user's saved searches"""
        # In production, you would have a saved_searches collection
        # For now, return empty
        return []
    
    async def _calculate_market_health_index(self, db, since: datetime) -> Dict[str, Any]:
        """Calculate market health index"""
        # Get job posting trend
        jobs_last_week = await db["jobs"].count_documents({
            "posted_date": {"$gte": since}
        })
        
        # Get previous week for comparison
        two_weeks_ago = since - timedelta(days=7)
        jobs_previous_week = await db["jobs"].count_documents({
            "posted_date": {"$gte": two_weeks_ago, "$lt": since}
        })
        
        # Calculate growth
        growth = 0
        if jobs_previous_week > 0:
            growth = ((jobs_last_week - jobs_previous_week) / jobs_previous_week) * 100
        
        # Calculate diversity (different companies)
        companies_pipeline = [
            {"$match": {"posted_date": {"$gte": since}}},
            {"$group": {"_id": "$company"}},
            {"$count": "company_count"}
        ]
        company_result = await db["jobs"].aggregate(companies_pipeline).to_list(length=1)
        company_count = company_result[0]["company_count"] if company_result else 0
        
        # Calculate health score (0-100)
        health_score = 0
        
        # Job volume score (0-40)
        if jobs_last_week > 1000:
            health_score += 40
        elif jobs_last_week > 500:
            health_score += 30
        elif jobs_last_week > 200:
            health_score += 20
        elif jobs_last_week > 50:
            health_score += 10
        
        # Growth score (0-30)
        if growth > 20:
            health_score += 30
        elif growth > 10:
            health_score += 20
        elif growth > 0:
            health_score += 10
        elif growth > -10:
            health_score += 5
        
        # Diversity score (0-30)
        if company_count > 100:
            health_score += 30
        elif company_count > 50:
            health_score += 20
        elif company_count > 20:
            health_score += 10
        
        health_score = min(100, health_score)
        
        return {
            "score": health_score,
            "level": self._get_health_level(health_score),
            "indicators": {
                "job_volume": jobs_last_week,
                "growth_rate": round(growth, 1),
                "company_diversity": company_count
            }
        }
    
    def _get_health_level(self, score: float) -> str:
        """Get health level from score"""
        if score >= 80:
            return "Excellent"
        elif score >= 60:
            return "Good"
        elif score >= 40:
            return "Moderate"
        elif score >= 20:
            return "Poor"
        else:
            return "Very Poor"
    
    def _get_empty_stats(self) -> Dict[str, Any]:
        """Return empty stats when there's an error"""
        return {
            "overview": {"total_jobs": 0, "active_jobs": 0, "total_users": 0, "active_alerts": 0},
            "daily_metrics": {"jobs_added_today": 0, "weekly_growth_percentage": 0},
            "sources": {"top_sources": [], "source_distribution": []},
            "system_health": {"status": "unknown", "components": {}, "issues": ["Service unavailable"]},
            "trends": {"daily_trend": [], "top_growing_skills": [], "peak_hours": []}
        }
    
    def _get_empty_user_stats(self) -> Dict[str, Any]:
        """Return empty user stats when there's an error"""
        return {
            "user_stats": {"alerts": {"total": 0, "active": 0}, "preferences": {}, "recommendations_count": 0},
            "market_stats": {"jobs_today": 0, "jobs_this_week": 0, "remote_percentage": 0},
            "recommendations": ["Unable to load recommendations at this time"],
            "last_updated": datetime.utcnow().isoformat()
        }

# Global instance
dashboard_manager = DashboardManager()
from fastapi import APIRouter, Depends, HTTPException, Query
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import logging
import pandas as pd
import numpy as np

from api.models.schemas import AnalyticsRequest, AnalyticsTimeframe
from api.dependencies import get_current_active_user
from api.models.database import get_database

router = APIRouter()
logger = logging.getLogger(__name__)

@router.post("/dashboard")
async def get_dashboard_analytics(
    request: AnalyticsRequest,
    current_user = Depends(get_current_active_user)
):
    """
    Get dashboard analytics data
    """
    try:
        db = await get_database()
        
        # Calculate time range
        end_date = datetime.utcnow()
        start_date = _calculate_start_date(end_date, request.timeframe)
        
        # Build base query
        base_query = {"posted_date": {"$gte": start_date, "$lte": end_date}}
        
        # Apply filters
        if request.filters:
            base_query.update(request.filters)
        
        # Get data based on metric
        if request.metric == "job_count":
            data = await _get_job_count_metrics(db, base_query, request.timeframe)
        elif request.metric == "salary_trends":
            data = await _get_salary_trends(db, base_query, request.timeframe)
        elif request.metric == "skill_trends":
            data = await _get_skill_trends(db, base_query)
        elif request.metric == "company_activity":
            data = await _get_company_activity(db, base_query, request.timeframe)
        elif request.metric == "location_insights":
            data = await _get_location_insights(db, base_query)
        else:
            raise HTTPException(status_code=400, detail="Invalid metric")
        
        return {
            "timeframe": request.timeframe,
            "metric": request.metric,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "data": data
        }
        
    except Exception as e:
        logger.error(f"❌ Error getting analytics: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/trending-skills")
async def get_trending_skills_analytics(
    days: int = Query(30, ge=1, le=365),
    limit: int = Query(10, le=50),
    current_user = Depends(get_current_active_user)
):
    """
    Get trending skills analytics
    """
    try:
        db = await get_database()
        
        cutoff_date = datetime.utcnow() - timedelta(days=days)
        
        pipeline = [
            {"$match": {"posted_date": {"$gte": cutoff_date}}},
            {"$project": {"tags": "$ai_tags", "posted_date": 1}},
            {"$unwind": "$tags"},
            {"$group": {
                "_id": "$tags",
                "count": {"$sum": 1},
                "avg_salary": {"$avg": "$salary_min"},
                "companies": {"$addToSet": "$company"}
            }},
            {"$project": {
                "skill": "$_id",
                "count": 1,
                "avg_salary": 1,
                "company_count": {"$size": "$companies"},
                "growth": 0  # Would calculate compared to previous period
            }},
            {"$sort": {"count": -1}},
            {"$limit": limit}
        ]
        
        results = await db["jobs"].aggregate(pipeline).to_list(length=limit)
        
        return {
            "time_period_days": days,
            "skills": results
        }
        
    except Exception as e:
        logger.error(f"❌ Error getting trending skills: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/salary-insights")
async def get_salary_insights(
    job_title: Optional[str] = Query(None),
    location: Optional[str] = Query(None),
    experience_level: Optional[str] = Query(None),
    current_user = Depends(get_current_active_user)
):
    """
    Get salary insights for specific criteria
    """
    try:
        db = await get_database()
        
        query = {"status": "active"}
        
        if job_title:
            query["title"] = {"$regex": job_title, "$options": "i"}
        
        if location:
            query["location"] = {"$regex": location, "$options": "i"}
        
        if experience_level:
            query["experience_level"] = experience_level
        
        pipeline = [
            {"$match": query},
            {"$match": {"salary_min": {"$ne": None}, "salary_max": {"$ne": None}}},
            {"$group": {
                "_id": None,
                "avg_min": {"$avg": "$salary_min"},
                "avg_max": {"$avg": "$salary_max"},
                "min_salary": {"$min": "$salary_min"},
                "max_salary": {"$max": "$salary_max"},
                "median_min": {"$median": {"input": "$salary_min", "method": "approximate"}},
                "median_max": {"$median": {"input": "$salary_max", "method": "approximate"}},
                "count": {"$sum": 1},
                "companies": {"$addToSet": "$company"}
            }},
            {"$project": {
                "salary_range": {
                    "average": {"min": "$avg_min", "max": "$avg_max"},
                    "overall": {"min": "$min_salary", "max": "$max_salary"},
                    "median": {"min": "$median_min", "max": "$median_max"}
                },
                "job_count": "$count",
                "company_count": {"$size": "$companies"},
                "companies": {"$slice": ["$companies", 10]}
            }}
        ]
        
        results = await db["jobs"].aggregate(pipeline).to_list(length=1)
        
        if not results:
            return {"message": "No salary data available for the specified criteria"}
        
        return results[0]
        
    except Exception as e:
        logger.error(f"❌ Error getting salary insights: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/market-health")
async def get_market_health(
    location: Optional[str] = Query(None),
    industry: Optional[str] = Query(None),
    current_user = Depends(get_current_active_user)
):
    """
    Get job market health indicators
    """
    try:
        db = await get_database()
        
        now = datetime.utcnow()
        last_week = now - timedelta(days=7)
        last_month = now - timedelta(days=30)
        
        base_query = {"status": "active"}
        if location:
            base_query["location"] = {"$regex": location, "$options": "i"}
        
        # Get job posting trends
        weekly_jobs = await db["jobs"].count_documents({
            **base_query,
            "posted_date": {"$gte": last_week}
        })
        
        monthly_jobs = await db["jobs"].count_documents({
            **base_query,
            "posted_date": {"$gte": last_month}
        })
        
        # Calculate week-over-week growth
        two_weeks_ago = now - timedelta(days=14)
        previous_week_jobs = await db["jobs"].count_documents({
            **base_query,
            "posted_date": {"$gte": two_weeks_ago, "$lt": last_week}
        })
        
        wow_growth = 0
        if previous_week_jobs > 0:
            wow_growth = ((weekly_jobs - previous_week_jobs) / previous_week_jobs) * 100
        
        # Get remote job percentage
        remote_jobs = await db["jobs"].count_documents({
            **base_query,
            "remote_ok": True,
            "posted_date": {"$gte": last_month}
        })
        
        remote_percentage = 0
        if monthly_jobs > 0:
            remote_percentage = (remote_jobs / monthly_jobs) * 100
        
        # Get top companies hiring
        pipeline = [
            {"$match": {**base_query, "posted_date": {"$gte": last_month}}},
            {"$group": {
                "_id": "$company",
                "job_count": {"$sum": 1},
                "avg_salary": {"$avg": "$salary_min"}
            }},
            {"$sort": {"job_count": -1}},
            {"$limit": 5}
        ]
        
        top_companies = await db["jobs"].aggregate(pipeline).to_list(length=5)
        
        # Calculate market health score (0-100)
        health_score = _calculate_market_health_score(
            weekly_jobs, wow_growth, remote_percentage, len(top_companies)
        )
        
        return {
            "market_health_score": health_score,
            "trends": {
                "jobs_last_week": weekly_jobs,
                "jobs_last_month": monthly_jobs,
                "week_over_week_growth": round(wow_growth, 1),
                "remote_job_percentage": round(remote_percentage, 1)
            },
            "top_companies": top_companies,
            "assessment": _get_market_assessment(health_score)
        }
        
    except Exception as e:
        logger.error(f"❌ Error getting market health: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/competition-analysis")
async def get_competition_analysis(
    job_title: str = Query(...),
    location: Optional[str] = Query(None),
    current_user = Depends(get_current_active_user)
):
    """
    Analyze competition for specific job titles
    """
    try:
        db = await get_database()
        
        query = {
            "status": "active",
            "title": {"$regex": job_title, "$options": "i"},
            "posted_date": {"$gte": datetime.utcnow() - timedelta(days=30)}
        }
        
        if location:
            query["location"] = {"$regex": location, "$options": "i"}
        
        # Get job count
        total_jobs = await db["jobs"].count_documents(query)
        
        # Get applications per job (simulated - in production would use real data)
        # For now, we'll use a random simulation
        import random
        avg_applications = random.randint(20, 200)
        
        # Get skill frequency
        pipeline = [
            {"$match": query},
            {"$unwind": "$ai_tags"},
            {"$group": {
                "_id": "$ai_tags",
                "count": {"$sum": 1},
                "frequency": {"$avg": 1.0}
            }},
            {"$sort": {"count": -1}},
            {"$limit": 10}
        ]
        
        top_skills = await db["jobs"].aggregate(pipeline).to_list(length=10)
        
        # Calculate competition score (0-100)
        competition_score = min(100, (avg_applications / 10) * (total_jobs / 100))
        
        return {
            "job_title": job_title,
            "location": location or "All locations",
            "competition_score": round(competition_score, 1),
            "metrics": {
                "total_jobs_last_30_days": total_jobs,
                "estimated_applications_per_job": avg_applications,
                "estimated_total_applicants": total_jobs * avg_applications
            },
            "top_required_skills": top_skills,
            "recommendations": _get_competition_recommendations(competition_score, top_skills)
        }
        
    except Exception as e:
        logger.error(f"❌ Error getting competition analysis: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

async def _get_job_count_metrics(db, base_query, timeframe):
    """Get job count metrics over time"""
    # Group by time intervals
    if timeframe == AnalyticsTimeframe.DAILY:
        group_format = {"$dateToString": {"format": "%Y-%m-%d", "date": "$posted_date"}}
    elif timeframe == AnalyticsTimeframe.WEEKLY:
        group_format = {"$dateToString": {"format": "%Y-%W", "date": "$posted_date"}}
    elif timeframe == AnalyticsTimeframe.MONTHLY:
        group_format = {"$dateToString": {"format": "%Y-%m", "date": "$posted_date"}}
    else:  # YEARLY
        group_format = {"$dateToString": {"format": "%Y", "date": "$posted_date"}}
    
    pipeline = [
        {"$match": base_query},
        {"$group": {
            "_id": group_format,
            "count": {"$sum": 1},
            "remote_count": {"$sum": {"$cond": [{"$eq": ["$remote_ok", True]}, 1, 0]}},
            "avg_salary": {"$avg": "$salary_min"}
        }},
        {"$sort": {"_id": 1}}
    ]
    
    results = await db["jobs"].aggregate(pipeline).to_list(length=100)
    
    return {
        "timeline": results,
        "total_jobs": sum(r["count"] for r in results),
        "avg_daily_jobs": sum(r["count"] for r in results) / max(len(results), 1)
    }

async def _get_salary_trends(db, base_query, timeframe):
    """Get salary trends over time"""
    pipeline = [
        {"$match": {**base_query, "salary_min": {"$ne": None}}},
        {"$group": {
            "_id": "$experience_level",
            "avg_min": {"$avg": "$salary_min"},
            "avg_max": {"$avg": "$salary_max"},
            "count": {"$sum": 1},
            "min_salary": {"$min": "$salary_min"},
            "max_salary": {"$max": "$salary_max"}
        }},
        {"$sort": {"avg_min": -1}}
    ]
    
    results = await db["jobs"].aggregate(pipeline).to_list(length=10)
    
    # Also get location-based salaries
    location_pipeline = [
        {"$match": {**base_query, "salary_min": {"$ne": None}}},
        {"$group": {
            "_id": "$location",
            "avg_salary": {"$avg": "$salary_min"},
            "job_count": {"$sum": 1}
        }},
        {"$sort": {"avg_salary": -1}},
        {"$limit": 10}
    ]
    
    location_results = await db["jobs"].aggregate(location_pipeline).to_list(length=10)
    
    return {
        "by_experience": results,
        "by_location": location_results,
        "overall_avg": await _get_overall_avg_salary(db, base_query)
    }

async def _get_skill_trends(db, base_query):
    """Get trending skills"""
    pipeline = [
        {"$match": base_query},
        {"$unwind": "$ai_tags"},
        {"$group": {
            "_id": "$ai_tags",
            "count": {"$sum": 1},
            "avg_salary": {"$avg": "$salary_min"},
            "demand_growth": {"$stdDevSamp": "$salary_min"}  # Simplified growth metric
        }},
        {"$sort": {"count": -1}},
        {"$limit": 20}
    ]
    
    results = await db["jobs"].aggregate(pipeline).to_list(length=20)
    
    return {
        "top_skills": results,
        "emerging_skills": await _get_emerging_skills(db, base_query)
    }

async def _get_company_activity(db, base_query, timeframe):
    """Get company hiring activity"""
    pipeline = [
        {"$match": base_query},
        {"$group": {
            "_id": "$company",
            "job_count": {"$sum": 1},
            "avg_salary": {"$avg": "$salary_min"},
            "locations": {"$addToSet": "$location"},
            "job_types": {"$addToSet": "$job_type"}
        }},
        {"$sort": {"job_count": -1}},
        {"$limit": 15}
    ]
    
    results = await db["jobs"].aggregate(pipeline).to_list(length=15)
    
    return {
        "top_companies": results,
        "total_companies": len(results),
        "hiring_intensity": await _get_hiring_intensity(db, base_query)
    }

async def _get_location_insights(db, base_query):
    """Get location-based insights"""
    pipeline = [
        {"$match": base_query},
        {"$group": {
            "_id": "$location",
            "job_count": {"$sum": 1},
            "avg_salary": {"$avg": "$salary_min"},
            "remote_percentage": {
                "$avg": {"$cond": [{"$eq": ["$remote_ok", True]}, 1, 0]}
            },
            "top_companies": {"$addToSet": "$company"}
        }},
        {"$project": {
            "location": "$_id",
            "job_count": 1,
            "avg_salary": 1,
            "remote_percentage": {"$multiply": ["$remote_percentage", 100]},
            "company_count": {"$size": "$top_companies"}
        }},
        {"$sort": {"job_count": -1}},
        {"$limit": 15}
    ]
    
    results = await db["jobs"].aggregate(pipeline).to_list(length=15)
    
    return {
        "top_locations": results,
        "remote_adoption": sum(r.get("remote_percentage", 0) for r in results) / len(results) if results else 0
    }

async def _get_overall_avg_salary(db, base_query):
    """Get overall average salary"""
    pipeline = [
        {"$match": {**base_query, "salary_min": {"$ne": None}}},
        {"$group": {
            "_id": None,
            "avg_min": {"$avg": "$salary_min"},
            "avg_max": {"$avg": "$salary_max"},
            "median_min": {"$median": {"input": "$salary_min", "method": "approximate"}},
            "median_max": {"$median": {"input": "$salary_max", "method": "approximate"}}
        }}
    ]
    
    results = await db["jobs"].aggregate(pipeline).to_list(length=1)
    
    return results[0] if results else {}

async def _get_emerging_skills(db, base_query):
    """Get emerging skills (skills with rapid growth)"""
    # Compare last 30 days vs previous 30 days
    now = datetime.utcnow()
    recent_start = now - timedelta(days=30)
    previous_start = now - timedelta(days=60)
    
    # Recent skills
    recent_pipeline = [
        {"$match": {**base_query, "posted_date": {"$gte": recent_start}}},
        {"$unwind": "$ai_tags"},
        {"$group": {"_id": "$ai_tags", "recent_count": {"$sum": 1}}}
    ]
    
    # Previous skills
    previous_pipeline = [
        {"$match": {**base_query, "posted_date": {"$gte": previous_start, "$lt": recent_start}}},
        {"$unwind": "$ai_tags"},
        {"$group": {"_id": "$ai_tags", "previous_count": {"$sum": 1}}}
    ]
    
    recent_results = await db["jobs"].aggregate(recent_pipeline).to_list(length=50)
    previous_results = await db["jobs"].aggregate(previous_pipeline).to_list(length=50)
    
    # Convert to dictionaries for easier lookup
    recent_dict = {r["_id"]: r["recent_count"] for r in recent_results}
    previous_dict = {r["_id"]: r["previous_count"] for r in previous_results}
    
    # Calculate growth
    emerging_skills = []
    for skill, recent_count in recent_dict.items():
        previous_count = previous_dict.get(skill, 0)
        if previous_count > 0:
            growth = ((recent_count - previous_count) / previous_count) * 100
            if growth > 50:  # More than 50% growth
                emerging_skills.append({
                    "skill": skill,
                    "recent_count": recent_count,
                    "previous_count": previous_count,
                    "growth_percentage": round(growth, 1)
                })
    
    # Sort by growth
    emerging_skills.sort(key=lambda x: x["growth_percentage"], reverse=True)
    
    return emerging_skills[:10]

async def _get_hiring_intensity(db, base_query):
    """Calculate hiring intensity score"""
    # Count jobs in last 7 days
    last_week = datetime.utcnow() - timedelta(days=7)
    recent_jobs = await db["jobs"].count_documents({
        **base_query,
        "posted_date": {"$gte": last_week}
    })
    
    # Count jobs in previous 7 days
    two_weeks_ago = last_week - timedelta(days=7)
    previous_jobs = await db["jobs"].count_documents({
        **base_query,
        "posted_date": {"$gte": two_weeks_ago, "$lt": last_week}
    })
    
    # Calculate intensity
    if previous_jobs > 0:
        intensity = (recent_jobs - previous_jobs) / previous_jobs
    else:
        intensity = 1 if recent_jobs > 0 else 0
    
    return {
        "recent_jobs": recent_jobs,
        "previous_jobs": previous_jobs,
        "intensity_score": round(intensity, 2),
        "trend": "increasing" if intensity > 0.1 else "decreasing" if intensity < -0.1 else "stable"
    }

def _calculate_start_date(end_date: datetime, timeframe: AnalyticsTimeframe) -> datetime:
    """Calculate start date based on timeframe"""
    if timeframe == AnalyticsTimeframe.DAILY:
        return end_date - timedelta(days=7)
    elif timeframe == AnalyticsTimeframe.WEEKLY:
        return end_date - timedelta(weeks=8)
    elif timeframe == AnalyticsTimeframe.MONTHLY:
        return end_date - timedelta(days=180)
    else:  # YEARLY
        return end_date - timedelta(days=365)

def _calculate_market_health_score(weekly_jobs, wow_growth, remote_percentage, company_diversity):
    """Calculate market health score (0-100)"""
    score = 0
    
    # Weekly jobs score (0-40)
    if weekly_jobs > 1000:
        score += 40
    elif weekly_jobs > 500:
        score += 30
    elif weekly_jobs > 200:
        score += 20
    elif weekly_jobs > 50:
        score += 10
    
    # Growth score (0-30)
    if wow_growth > 20:
        score += 30
    elif wow_growth > 10:
        score += 20
    elif wow_growth > 0:
        score += 10
    elif wow_growth > -10:
        score += 5
    
    # Remote work score (0-20)
    score += min(20, remote_percentage / 5)
    
    # Company diversity score (0-10)
    score += min(10, company_diversity * 2)
    
    return min(100, round(score))

def _get_market_assessment(health_score):
    """Get market assessment based on health score"""
    if health_score >= 80:
        return {
            "level": "Excellent",
            "description": "Very active job market with strong growth",
            "recommendation": "Good time to apply and negotiate"
        }
    elif health_score >= 60:
        return {
            "level": "Good",
            "description": "Healthy job market with moderate activity",
            "recommendation": "Favorable conditions for job seekers"
        }
    elif health_score >= 40:
        return {
            "level": "Moderate",
            "description": "Average job market activity",
            "recommendation": "Be selective in applications"
        }
    elif health_score >= 20:
        return {
            "level": "Slow",
            "description": "Below average job market activity",
            "recommendation": "Consider expanding search criteria"
        }
    else:
        return {
            "level": "Poor",
            "description": "Limited job opportunities",
            "recommendation": "Focus on skill development and networking"
        }

def _get_competition_recommendations(competition_score, top_skills):
    """Get recommendations based on competition analysis"""
    recommendations = []
    
    if competition_score > 80:
        recommendations.append("Highly competitive field - focus on niche skills")
        recommendations.append("Consider less saturated locations or remote positions")
        recommendations.append("Network extensively before applying")
    elif competition_score > 60:
        recommendations.append("Moderate competition - tailor applications carefully")
        recommendations.append("Highlight specific skills mentioned in job descriptions")
        recommendations.append("Follow up on applications")
    elif competition_score > 40:
        recommendations.append("Average competition - good opportunities available")
        recommendations.append("Apply to multiple positions to increase chances")
    else:
        recommendations.append("Lower competition - good time to apply")
        recommendations.append("Focus on quality over quantity of applications")
    
    # Skill-specific recommendations
    if top_skills:
        top_skill_names = [skill["_id"] for skill in top_skills[:3]]
        recommendations.append(f"Master these key skills: {', '.join(top_skill_names)}")
    
    return recommendations
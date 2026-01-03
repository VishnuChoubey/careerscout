from fastapi import APIRouter, Depends, HTTPException, Query, BackgroundTasks
from typing import List, Optional
from datetime import datetime, timedelta
import logging

from api.models.schemas import Job, JobCreate, SearchQuery
from api.dependencies import get_current_active_user
from api.models.database import get_database
from scraper.scraper import JobScraper
from ai.classifier import JobClassifier

router = APIRouter()
logger = logging.getLogger(__name__)

@router.get("/", response_model=List[Job])
async def search_jobs(
    query: Optional[str] = Query(None),
    location: Optional[str] = Query(None),
    page: int = Query(1, ge=1),
    limit: int = Query(20, le=100),
    current_user = Depends(get_current_active_user)
):
    """
    Search jobs with filters
    """
    db = await get_database()
    
    # Build query filter
    filter_query = {"status": "active"}
    
    if query:
        filter_query["$text"] = {"$search": query}
    
    if location:
        filter_query["location"] = {"$regex": location, "$options": "i"}
    
    skip = (page - 1) * limit
    
    # Get jobs with pagination
    cursor = db["jobs"].find(filter_query).skip(skip).limit(limit).sort("posted_date", -1)
    jobs = await cursor.to_list(length=limit)
    
    return [Job(**job) for job in jobs]

@router.post("/search", response_model=List[Job])
async def advanced_search(
    search_query: SearchQuery,
    current_user = Depends(get_current_active_user)
):
    """
    Advanced job search with multiple filters
    """
    db = await get_database()
    
    filter_query = {"status": "active"}
    
    # Text search
    if search_query.query:
        filter_query["$text"] = {"$search": search_query.query}
    
    # Location filter
    if search_query.location:
        filter_query["location"] = {"$regex": search_query.location, "$options": "i"}
    
    # Remote filter
    if search_query.remote_ok is not None:
        filter_query["remote_ok"] = search_query.remote_ok
    
    # Job type filter
    if search_query.job_type:
        filter_query["job_type"] = search_query.job_type
    
    # Experience level filter
    if search_query.experience_level:
        filter_query["experience_level"] = search_query.experience_level
    
    skip = (search_query.page - 1) * search_query.limit
    
    cursor = db["jobs"].find(filter_query).skip(skip).limit(search_query.limit).sort("posted_date", -1)
    jobs = await cursor.to_list(length=search_query.limit)
    
    return [Job(**job) for job in jobs]

@router.get("/{job_id}", response_model=Job)
async def get_job(
    job_id: str,
    current_user = Depends(get_current_active_user)
):
    """
    Get job by ID
    """
    db = await get_database()
    
    job = await db["jobs"].find_one({"_id": job_id})
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    return Job(**job)

@router.post("/scrape")
async def scrape_jobs(
    keywords: List[str] = Query(...),
    location: str = Query("remote"),
    background_tasks: BackgroundTasks = None,
    current_user = Depends(get_current_active_user)
):
    """
    Trigger job scraping for specific keywords
    """
    background_tasks.add_task(run_scraping, keywords, location)
    
    return {
        "message": "Scraping started in background",
        "keywords": keywords,
        "location": location
    }

async def run_scraping(keywords: List[str], location: str):
    """Background task to run scraping"""
    try:
        scraper = JobScraper()
        jobs = await scraper.scrape_google_jobs(keywords, location)
        
        db = await get_database()
        
        # Process and save jobs
        classifier = JobClassifier()
        for job_data in jobs:
            # Check if job already exists
            existing = await db["jobs"].find_one({"url": job_data["url"]})
            if existing:
                continue
            
            # Create job with AI processing
            job_create = JobCreate(**job_data)
            
            # AI processing
            job_dict = job_create.dict()
            job_dict["ai_summary"] = await classifier.summarize_job(job_dict)
            job_dict["ai_tags"] = await classifier.extract_tags(job_dict)
            job_dict["job_type"] = await classifier.classify_job_type(job_dict)
            job_dict["experience_level"] = await classifier.classify_experience(job_dict)
            
            # Save to database
            result = await db["jobs"].insert_one(job_dict)
            
            # Add to vector store
            from rag.vector_store import add_job_to_vector_store
            await add_job_to_vector_store(job_dict, str(result.inserted_id))
        
        logger.info(f"Scraped and processed {len(jobs)} jobs")
        
    except Exception as e:
        logger.error(f"Error in scraping task: {e}")

@router.get("/trending/skills")
async def get_trending_skills(
    days: int = Query(30, ge=1, le=365),
    limit: int = Query(10, le=50),
    current_user = Depends(get_current_active_user)
):
    """
    Get trending skills from recent job postings
    """
    db = await get_database()
    
    # Get jobs from last N days
    cutoff_date = datetime.utcnow() - timedelta(days=days)
    
    pipeline = [
        {"$match": {"posted_date": {"$gte": cutoff_date}}},
        {"$project": {"tags": "$ai_tags"}},
        {"$unwind": "$tags"},
        {"$group": {"_id": "$tags", "count": {"$sum": 1}}},
        {"$sort": {"count": -1}},
        {"$limit": limit}
    ]
    
    results = await db["jobs"].aggregate(pipeline).to_list(length=limit)
    
    return [{"skill": r["_id"], "count": r["count"]} for r in results]

# In scraper.py or routes/jobs.py
async def process_scraped_job(job_data):
    # Get AI classification
    classification = await classify_job_with_ai(job_data)
    
    # Get summary
    summary = await summarize_job_with_ai(job_data)
    
    # Merge with job data
    job_data.update({
        "ai_tags": classification.get("tags", []),
        "job_type": classification.get("job_type"),
        "experience_level": classification.get("experience_level"),
        "ai_summary": summary,
        "salary_estimate": classification.get("salary_estimate")
    })
    
    return job_data
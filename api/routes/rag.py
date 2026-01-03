from fastapi import APIRouter, Depends, HTTPException
from typing import List, Dict, Any
import logging

from api.models.schemas import RAGQuery
from api.dependencies import get_current_active_user
from rag.retriever import rag_retriever
from rag.vector_store import vector_store
from ai.classifier import JobClassifier
from ai.summarizer import JobSummarizer

router = APIRouter()
logger = logging.getLogger(__name__)

@router.post("/search")
async def rag_search(
    query: RAGQuery,
    current_user = Depends(get_current_active_user)
):
    """
    Semantic search for jobs using RAG
    """
    try:
        # Retrieve relevant jobs
        jobs = await rag_retriever.retrieve_relevant_jobs(
            query=query.question,
            filters=query.filters,
            top_k=10
        )
        
        if not jobs:
            return {
                "results": [],
                "answer": "No jobs found matching your criteria.",
                "suggestions": ["Try broadening your search terms", "Remove some filters"]
            }
        
        # Generate intelligent answer
        answer = await _generate_intelligent_answer(query.question, jobs)
        
        # Generate follow-up suggestions
        suggestions = await _generate_suggestions(query.question, jobs)
        
        return {
            "results": jobs,
            "answer": answer,
            "suggestions": suggestions,
            "total_results": len(jobs)
        }
        
    except Exception as e:
        logger.error(f"❌ Error in RAG search: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.post("/similar/{job_id}")
async def find_similar_jobs(
    job_id: str,
    limit: int = 5,
    current_user = Depends(get_current_active_user)
):
    """
    Find jobs similar to a given job
    """
    try:
        similar_jobs = await rag_retriever.find_similar_jobs(
            job_id=job_id,
            limit=limit
        )
        
        if not similar_jobs:
            raise HTTPException(status_code=404, detail="No similar jobs found")
        
        return {
            "job_id": job_id,
            "similar_jobs": similar_jobs,
            "count": len(similar_jobs)
        }
        
    except Exception as e:
        logger.error(f"❌ Error finding similar jobs: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.post("/ask-job")
async def ask_about_job(
    job_id: str,
    question: str,
    current_user = Depends(get_current_active_user)
):
    """
    Ask questions about a specific job
    """
    try:
        from api.models.database import get_database
        db = await get_database()
        
        # Get the job
        job = await db["jobs"].find_one({"_id": job_id})
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        
        # Generate answer based on job details
        answer = await _answer_job_question(job, question)
        
        return {
            "job_id": job_id,
            "question": question,
            "answer": answer,
            "job_title": job.get("title"),
            "company": job.get("company")
        }
        
    except Exception as e:
        logger.error(f"❌ Error answering job question: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.post("/compare-jobs")
async def compare_jobs(
    job_ids: List[str],
    current_user = Depends(get_current_active_user)
):
    """
    Compare multiple jobs
    """
    try:
        from api.models.database import get_database
        db = await get_database()
        
        if len(job_ids) < 2:
            raise HTTPException(status_code=400, detail="Provide at least 2 job IDs")
        
        # Get jobs
        jobs = []
        for job_id in job_ids:
            job = await db["jobs"].find_one({"_id": job_id})
            if job:
                jobs.append(job)
        
        if len(jobs) < 2:
            raise HTTPException(status_code=404, detail="Jobs not found")
        
        # Compare jobs
        summarizer = JobSummarizer()
        comparisons = []
        
        # Compare each pair
        for i in range(len(jobs)):
            for j in range(i + 1, len(jobs)):
                comparison = await summarizer.compare_jobs(jobs[i], jobs[j])
                
                comparisons.append({
                    "job1": {
                        "id": str(jobs[i]["_id"]),
                        "title": jobs[i]["title"],
                        "company": jobs[i]["company"]
                    },
                    "job2": {
                        "id": str(jobs[j]["_id"]),
                        "title": jobs[j]["title"],
                        "company": jobs[j]["company"]
                    },
                    "comparison": comparison
                })
        
        # Generate summary
        summary = await _generate_comparison_summary(jobs, comparisons)
        
        return {
            "jobs": [
                {
                    "id": str(job["_id"]),
                    "title": job["title"],
                    "company": job["company"],
                    "location": job.get("location"),
                    "job_type": job.get("job_type"),
                    "salary_min": job.get("salary_min"),
                    "salary_max": job.get("salary_max")
                }
                for job in jobs
            ],
            "comparisons": comparisons,
            "summary": summary
        }
        
    except Exception as e:
        logger.error(f"❌ Error comparing jobs: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/skill-gap/{job_id}")
async def analyze_skill_gap(
    job_id: str,
    user_skills: List[str],
    current_user = Depends(get_current_active_user)
):
    """
    Analyze skill gap between user and job requirements
    """
    try:
        from api.models.database import get_database
        db = await get_database()
        
        # Get the job
        job = await db["jobs"].find_one({"_id": job_id})
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        
        # Get job tags/skills
        job_tags = set(job.get("ai_tags", []))
        user_skills_set = set(user_skills)
        
        # Calculate matches and gaps
        matching_skills = job_tags.intersection(user_skills_set)
        missing_skills = job_tags - user_skills_set
        
        # Calculate match percentage
        match_percentage = 0
        if job_tags:
            match_percentage = (len(matching_skills) / len(job_tags)) * 100
        
        # Generate recommendations
        recommendations = []
        if missing_skills:
            recommendations.append(f"Learn these skills: {', '.join(list(missing_skills)[:5])}")
        
        if match_percentage < 50:
            recommendations.append("Consider gaining more relevant experience")
        elif match_percentage < 75:
            recommendations.append("You're a good match! Highlight your matching skills in your application")
        else:
            recommendations.append("Excellent match! You should definitely apply")
        
        return {
            "job_id": job_id,
            "job_title": job.get("title"),
            "match_percentage": round(match_percentage, 1),
            "matching_skills": list(matching_skills),
            "missing_skills": list(missing_skills),
            "recommendations": recommendations,
            "fit_level": _get_fit_level(match_percentage)
        }
        
    except Exception as e:
        logger.error(f"❌ Error analyzing skill gap: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

async def _generate_intelligent_answer(question: str, jobs: List[Dict]) -> str:
    """Generate intelligent answer based on retrieved jobs"""
    if not jobs:
        return "I couldn't find any jobs matching your search."
    
    # Count jobs by category
    companies = {}
    locations = {}
    job_types = {}
    
    for job in jobs:
        company = job.get("company", "Unknown")
        companies[company] = companies.get(company, 0) + 1
        
        location = job.get("location", "Unknown")
        locations[location] = locations.get(location, 0) + 1
        
        job_type = job.get("job_type", "Unknown")
        job_types[job_type] = job_types.get(job_type, 0) + 1
    
    # Find top categories
    top_company = max(companies.items(), key=lambda x: x[1])[0]
    top_location = max(locations.items(), key=lambda x: x[1])[0]
    top_job_type = max(job_types.items(), key=lambda x: x[1])[0]
    
    # Generate answer
    answer = f"I found {len(jobs)} jobs matching your search. "
    answer += f"Most jobs are from {top_company}, located in {top_location}, "
    answer += f"and are {top_job_type} positions. "
    
    if len(jobs) > 5:
        answer += f"The top matching jobs include positions like '{jobs[0].get('title')}' "
        answer += f"at {jobs[0].get('company')} and '{jobs[1].get('title')}' "
        answer += f"at {jobs[1].get('company')}."
    
    return answer

async def _generate_suggestions(question: str, jobs: List[Dict]) -> List[str]:
    """Generate follow-up suggestions"""
    suggestions = []
    
    if len(jobs) < 3:
        suggestions.append("Try broadening your search terms")
        suggestions.append("Consider remote positions for more options")
    elif len(jobs) > 15:
        suggestions.append("Try adding more specific filters")
        suggestions.append("Specify location or job type to narrow results")
    
    # Check for common filters that could help
    locations = set(job.get("location") for job in jobs[:5])
    if len(locations) > 1:
        suggestions.append(f"Filter by location: {', '.join(list(locations)[:3])}")
    
    job_types = set(job.get("job_type") for job in jobs[:5])
    if len(job_types) > 1:
        suggestions.append(f"Filter by job type: {', '.join(list(job_types)[:3])}")
    
    return suggestions[:5]

async def _answer_job_question(job: Dict, question: str) -> str:
    """Answer questions about a specific job"""
    question_lower = question.lower()
    
    if any(word in question_lower for word in ["salary", "pay", "compensation"]):
        salary_min = job.get("salary_min")
        salary_max = job.get("salary_max")
        
        if salary_min and salary_max:
            return f"The salary range for this position is ${salary_min:,.0f} - ${salary_max:,.0f} per year."
        elif salary_min:
            return f"The minimum salary for this position is ${salary_min:,.0f} per year."
        elif salary_max:
            return f"The maximum salary for this position is ${salary_max:,.0f} per year."
        else:
            return "Salary information is not specified for this position."
    
    elif any(word in question_lower for word in ["location", "where", "remote"]):
        location = job.get("location", "Not specified")
        remote_ok = job.get("remote_ok", False)
        
        answer = f"This position is located in {location}."
        if remote_ok:
            answer += " The position also allows remote work."
        
        return answer
    
    elif any(word in question_lower for word in ["experience", "level", "seniority"]):
        exp_level = job.get("experience_level", "Not specified")
        return f"This is an {exp_level} position."
    
    elif any(word in question_lower for word in ["type", "full-time", "contract"]):
        job_type = job.get("job_type", "Not specified")
        return f"This is a {job_type} position."
    
    elif any(word in question_lower for word in ["company", "employer"]):
        company = job.get("company", "Not specified")
        return f"This position is with {company}."
    
    elif any(word in question_lower for word in ["apply", "how to apply", "application"]):
        url = job.get("url")
        if url:
            return f"You can apply for this position at: {url}"
        else:
            return "Application URL is not provided. You may need to visit the company's career page."
    
    elif any(word in question_lower for word in ["description", "what", "role"]):
        description = job.get("description", "No description available.")
        if len(description) > 500:
            return description[:500] + "..."
        return description
    
    elif any(word in question_lower for word in ["requirements", "skills", "qualifications"]):
        tags = job.get("ai_tags", [])
        if tags:
            return f"The main requirements are: {', '.join(tags[:5])}."
        else:
            return "Please refer to the job description for specific requirements."
    
    else:
        return f"I can answer questions about salary, location, experience level, job type, company, application process, job description, or requirements for this position."

def _get_fit_level(match_percentage: float) -> str:
    """Get fit level based on match percentage"""
    if match_percentage >= 80:
        return "Excellent Fit"
    elif match_percentage >= 60:
        return "Good Fit"
    elif match_percentage >= 40:
        return "Moderate Fit"
    elif match_percentage >= 20:
        return "Poor Fit"
    else:
        return "Very Poor Fit"

async def _generate_comparison_summary(jobs: List[Dict], comparisons: List[Dict]) -> str:
    """Generate summary of job comparisons"""
    if len(jobs) == 2:
        # Simple comparison for two jobs
        job1 = jobs[0]
        job2 = jobs[1]
        
        summary = f"Comparing {job1['title']} at {job1['company']} "
        summary += f"with {job2['title']} at {job2['company']}.\n"
        
        if comparisons and comparisons[0]['comparison']['similarity_score'] > 0.7:
            summary += "These jobs are very similar. "
        else:
            summary += "These jobs have significant differences. "
        
        return summary
    
    # Multiple job comparison
    summary = f"Comparison of {len(jobs)} jobs:\n"
    
    # Find best paying
    max_salary = 0
    best_paying = None
    for job in jobs:
        salary = job.get("salary_max") or job.get("salary_min") or 0
        if salary > max_salary:
            max_salary = salary
            best_paying = job
    
    if best_paying:
        summary += f"Best paying: {best_paying['title']} at {best_paying['company']} (${max_salary:,.0f})\n"
    
    # Count remote jobs
    remote_count = sum(1 for job in jobs if job.get("remote_ok"))
    if remote_count:
        summary += f"{remote_count} out of {len(jobs)} positions offer remote work.\n"
    
    return summary